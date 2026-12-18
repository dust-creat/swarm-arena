# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Red-team controller built on the blue team's general autonomy stack.

Design boundary
---------------
Blue PoseEKF + BeliefGrid remain the navigation/exploration map used by
frontier/A*, V10 reachability, motion tracking and collision shielding.  A
separate red OccupancyMapper consumes the same PoseEKF estimate only for
high-resolution wall value, wall-tile fusion and final map submission.
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
import random
import time

import cv2
import numpy as np

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.utils.constants import (
    MAX_RANGE_LIDAR_SENSOR, RANGE_COMMUNICATION,
)

from . import blue_reference_core as blue
from .crossing import CrossingSchedule, center_reachable_goal, opposite_band_goal
from .mission import MissionManager
from .red_mapping_grid import RedSubmissionMap
from .graph_slam import GraphSLAM, MapPoseFilter
from .slam_navigation import SlamNavigationGrid
from .global_placement import GlobalBombMissionPlanner
from .deployment_escape import DeploymentEscape
from .finishing import FleetFinishCoordinator
from .communication import CommunicationCoordinator
from .group_mission import GroupMissionCoordinator, MissionPlanBook, assembly_quorum
from .sensing import capture_frame
from .exploration_value import select_exploration_goal, balanced_exploration_region
from .planning_schedule import SchedulePolicy
from .fleet_snapshot import FleetSnapshot
from .local_deployment import maybe_build_local_plan, _claims
from .placement_ledger import PlacementLedger
from .submission import (
    CLOSED_PLAYGROUND_BORDER_THICKNESS,
    SubmissionElection,
    add_closed_playground_boundary,
    refine_long_linear_wall_bands,
    shrink_submission_walls,
)


class _RedBlueController(blue.Controller):
    """Blue controller with a red submission-only map sidecar."""

    BOMB_RAY_HALF_WIDTH = .20
    LIDAR_CLEAR_RANGE = float(MAX_RANGE_LIDAR_SENSOR)

    # Ring drones periodically cross through the middle to reach drone 0's
    # radio range.  The probability itself comes from CrossingSchedule; these
    # are only the execution guards that keep a crossing from thrashing.
    CROSSING_COMM_RADIUS = float(RANGE_COMMUNICATION)
    CROSSING_ARRIVAL = 60.0
    CROSSING_COOLDOWN = 90

    def __init__(self, identifier, size, team_size, config, policy=None):
        super().__init__(identifier, size, team_size, config, policy=policy)
        self.red_map = RedSubmissionMap(size, identifier, team_size)
        self.grid = SlamNavigationGrid(size, cell=self.grid.cell,
                                      identifier=identifier, team_size=team_size)
        self.ekf = MapPoseFilter(self.ekf)
        self._graph_slam = GraphSLAM(self)
        self._lidar_localizer = self._graph_slam
        # Both map resolutions consume the same source-phased scans.
        self.config['mapping_interval'] = 1
        self.comm_override = False
        self.crossing = None                 # CrossingSchedule | None
        self.crossing_enabled = int(identifier) != 0
        self._crossing_target = None
        self._crossing_to_center = False
        self._crossing_cooldown_until = -10 ** 9
        self._crossing_rng = random.Random()
        self.crossing_events = deque(maxlen=64)
        self.thickwall = None
        self.thickwall_probe = True
        self._thickwall_last_scan = -10**9
        self._thickwall_probe_count = 0
        self._finish_explore_mode = False

    @classmethod
    def _red_bomb_beams(cls, observation):
        """Classify Lidar beams belonging to red bombs from semantic sensing.

        The semantic sensor is coarser than Lidar.  A BOMB semantic ray owns
        the neighboring Lidar rays within one semantic-ray spacing.  No world
        object, true pose or remembered bomb geometry is used.
        """
        if (observation.lidar is None or observation.angles is None
                or len(observation.lidar) != len(observation.angles)):
            return np.zeros(0, dtype=bool)
        bomb_angles = [
            float(d.angle) for d in (observation.detections or ())
            if d.kind == "BOMB" and not d.grasped
            and blue.finite((d.distance, d.angle), 2)
        ]
        if not bomb_angles:
            return np.zeros(len(observation.lidar), dtype=bool)
        angles = np.asarray(observation.angles, dtype=float)
        difference = (angles[:, None] - np.asarray(bomb_angles)[None, :]
                      + math.pi) % (2 * math.pi) - math.pi
        return np.any(np.abs(difference) <= cls.BOMB_RAY_HALF_WIDTH, axis=1)

    def observe(self, observation):
        # Bomb returns are excluded from wall evidence, while confirmed
        # placements also heal stale navigation hits at their surfaces.
        bomb_beams = self._red_bomb_beams(observation)
        observation.red_bomb_beams = bomb_beams
        super().observe(observation)
        bomb_beams = observation.red_bomb_beams
        if self.ekf.initialized:
            map_updated = self.red_map.update_from_ekf(observation, self.ekf.x, self.ekf.P)
            self._graph_slam.after_mapping(observation, self.ekf, map_updated)
            for message in observation.messages:
                if (isinstance(message, dict) and message.get("schema") == 1
                        and message.get("id") != self.id):
                    self.red_map.merge(message.get("red_wall"), self.t)
            for source, epoch in self.grid.snapshot_epochs.items():
                if source != self.id:
                    self._graph_slam.retire_remote_epochs(source, epoch)
            self.red_map.fusion.set_source_transforms(
                self.grid.source_transforms, self.grid.snapshot_epochs)
        if len(bomb_beams) and np.any(bomb_beams):
            lidar = np.asarray(observation.lidar, dtype=float).copy()
            lidar[bomb_beams] = self.LIDAR_CLEAR_RANGE
            observation.lidar = lidar
            self.o.lidar = lidar
        # Blue rescue target tracking is task-specific and must not leak into
        # place mode.  Keep only the sensor/map side-effects of bomb semantics.
        self.targets.clear()
        self.target = None
        self.claim_since = -1000
        self.claim_bid = math.inf
        if self.stage in ("APPROACH", "ALIGN", "GRASP", "SETTLE", "TRANSPORT",
                          "NARROW_TRANSPORT", "DOCK", "DELIVERY_SWEEP",
                          "CARGO_BACKOUT", "CLEAR_EXIT", "FIND_CENTER", "HOLDING"):
            self.stage = "EXPLORE"
            self.goal = None
            self.path = []

    def service_candidates(self):
        return []

    def _crossing_goal(self):
        """Probabilistic crossing before the deadline, persistent centre afterwards."""
        schedule = self.crossing
        if self.comm_override:
            self.cancel_crossing()
            return None
        if schedule is None or not self.crossing_enabled or not self.ekf.initialized:
            return None
        to_center = self.t >= schedule.assembly_step
        # Retarget an already-running crossing when the plan deadline arrives.
        if self._crossing_target is not None and to_center and not self._crossing_to_center:
            goal = center_reachable_goal(self.grid, self.ekf.x[:2])
            self._crossing_target = np.asarray(goal, dtype=float)
            self._crossing_to_center = True
            print("[red-cross] " + json.dumps({
                "event": "retarget_center", "identifier": int(self.id),
                "step": int(self.t),
                "to": [round(float(goal[0]), 1), round(float(goal[1]), 1)],
            }, ensure_ascii=True))
        if self._crossing_target is not None:
            # After the forced step, rendezvous persists even at the goal:
            # leaving the centre to explore and re-triggering it defeats contact.
            if to_center and self._crossing_to_center:
                return self._crossing_target
            rejected_until = self.rejected.get(
                self.grid.index(self._crossing_target), -1)
            if (rejected_until > self.t or
                    float(np.linalg.norm(self.ekf.x[:2] - self._crossing_target))
                    <= self.CROSSING_ARRIVAL):
                self._crossing_target = None
                self._crossing_cooldown_until = self.t + self.CROSSING_COOLDOWN
                return None
            return self._crossing_target
        # Before the forced step, preserve the original probabilistic crossing.
        # Afterwards an unassigned drone heads to the centre deterministically.
        if not to_center:
            if self.t < self._crossing_cooldown_until:
                return None
            probability = schedule.probability(self.t)
            if probability <= 0.0 or self._crossing_rng.random() >= probability:
                return None
        else:
            probability = 1.0
        goal = (center_reachable_goal(self.grid, self.ekf.x[:2]) if to_center
                else opposite_band_goal(
                    self.grid, self.ekf.x[:2],
                    getattr(self.grid, "candidate_region", None),
                    comm_radius=self.CROSSING_COMM_RADIUS,
                ))
        if goal is None or (not to_center and
                float(np.linalg.norm(self.ekf.x[:2] - goal)) <= self.CROSSING_ARRIVAL):
            self._crossing_cooldown_until = self.t + self.CROSSING_COOLDOWN
            return None
        self._crossing_target = np.asarray(goal, dtype=float)
        self._crossing_to_center = to_center
        self.crossing_events.append((
            int(self.t), round(float(probability), 3),
            round(float(goal[0]), 1), round(float(goal[1]), 1),
        ))
        print("[red-cross] " + json.dumps({
            "identifier": int(self.id), "step": int(self.t),
            "p": round(float(probability), 3),
            "mode": "center" if to_center else "opposite",
            "from": [round(float(v), 1) for v in self.ekf.x[:2]],
            "to": [round(float(goal[0]), 1), round(float(goal[1]), 1)],
        }, ensure_ascii=True))
        return self._crossing_target

    def cancel_crossing(self):
        """A received bomb assignment immediately supersedes rendezvous."""
        self._crossing_target = None
        self._crossing_to_center = False
        if self.stage == "CROSSING":
            self.goal = None
            self.path = []
            self.stage = "EXPLORE"

    def decide(self):
        # Blue's normal decision timeout can be 150 steps.  Switch an active
        # opposite-side crossing immediately at the forced-plan step.
        if (self.stage == "CROSSING" and self._crossing_target is not None
                and self.crossing is not None
                and self.t >= self.crossing.assembly_step
                and not self._crossing_to_center):
            self.choose()
        return super().decide()

    def choose(self):
        """Choose red exploration goals by comparable *future* value.

        The ordinary 150-step decision evaluation is not a forced target
        switch. Crossing and bomb-delivery deadlines remain higher priority.
        """
        finish_explore = getattr(self, '_finish_explore_mode', False)
        position = self.ekf.x[:2]
        preferred = (None if finish_explore else
                     getattr(self.grid, 'exploration_region', None))
        region = (None if finish_explore else
                  preferred if preferred is not None else
                  getattr(self.grid, "candidate_region", None))
        frontier = self.grid.candidates(
            position, self.id, self.team_size, self.peers, self.t, self.rejected,
            candidate_region=region,
        )
        if not frontier and preferred is not None:
            region = None
            frontier = self.grid.candidates(
                position, self.id, self.team_size, self.peers, self.t,
                self.rejected, candidate_region=None)
        previous = (np.asarray(self.goal, float).copy()
                    if self.stage == 'EXPLORE' and self.goal is not None else None)
        self.target = None
        crossing = self._crossing_goal()
        if crossing is not None:
            self.option = "EXPLORE"
            self.stage = "CROSSING"
            self.goal = np.asarray(crossing, dtype=float).copy()
            self.path = []
            self.last_decision = self.t
            self.event("OPTION", option=self.option, target=None)
            return
        if frontier:
            if self.thickwall is not None and self.thickwall_probe and self.t >= 120:
                if self.t - self._thickwall_last_scan >= 90:
                    self._thickwall_last_scan = self.t
                    support = self.red_map.submission_support()
                    support, _, _ = self.red_map.mapper.suppress_disposal_support(support)
                    self.thickwall.infer(support, self.thickwall.navigation_grid(self.grid))
                probe = self.thickwall.prefer_frontier(frontier, position)
                if probe is not None and not np.array_equal(probe, frontier[0]):
                    # Thick-wall candidates participate in the same score,
                    # rather than bypassing the switching decision entirely.
                    frontier = [probe] + list(frontier)
                    self._thickwall_probe_count += 1
            goal, reason, value = select_exploration_goal(
                self.grid, position, frontier, previous, self.peers,
                region=region,
                require_new=preferred is not None and not finish_explore,
                verified_only=finish_explore or preferred is not None,
            )
            if goal is None and finish_explore:
                # Let execution A* try a frontier rejected by the bounded
                # candidate route checks; failed routes already have cooldown.
                goal, reason, value = select_exploration_goal(
                    self.grid, position, frontier, previous, self.peers,
                    require_new=False, verified_only=False)
                reason = 'finish_explore_' + reason
            if goal is None and preferred is not None and not finish_explore:
                # A completed or unreachable responsibility area must not trap
                # a carrier while another acquired-map region remains unseen.
                alternatives = self.grid.candidates(
                    position, self.id, self.team_size, self.peers, self.t,
                    self.rejected, candidate_region=None)
                goal, reason, value = select_exploration_goal(
                    self.grid, position, alternatives, previous, self.peers,
                    require_new=True, verified_only=True)
                reason = 'cross_region_' + reason
            self.option = "EXPLORE"
            self.stage = "EXPLORE"
            self._exploration_choice_reason = reason
            self._exploration_choice_utility = (
                value['utility'] if value is not None else None)
            # Keep the validated path and last_plan when the actual goal stays
            # the same; periodic evaluation is NOT 18-step route refreshing.
            changed = (self.goal is None or goal is None
                       or np.linalg.norm(np.asarray(self.goal)-goal) > self.grid.cell)
            if changed:
                old = self.goal
                self.goal = None if goal is None else np.asarray(goal, float).copy()
                self.path = []
                self.event('EXPLORE_GOAL', reason=reason,
                           previous=None if old is None else np.asarray(old).tolist(),
                           goal=None if goal is None else np.asarray(goal).tolist(),
                           utility=self._exploration_choice_utility)
        else:
            self.option = "RELOCALIZE"
            self.stage = "RELOCALIZE"
            self.goal = None
            self.path = []
            self._exploration_choice_reason = 'no_candidates'
            self._exploration_choice_utility = None
        if self.goal is None:
            retry_interval = max(1, int(self.config.get('replan_interval', 18)))
            self.plan_retry_at = max(
                getattr(self, 'plan_retry_at', 0), self.t + retry_interval)
        else:
            self.plan_retry_at = 0
        self.last_decision = self.t
        self.event('OPTION', option=self.option, target=None)

    def red_message(self, peer_states=(), preferred_peer=None):
        """Blue navigation delta plus an independent red wall-tile payload."""
        packet = super().message()
        if packet is None:
            return None
        keep = ("schema", "id", "t", "p", "v", "goal", "option", "stage", "tiles", "ack")
        result = {key: packet[key] for key in keep if key in packet}
        result["red_wall"] = self.red_map.payload(
            self.t, peer_states=peer_states, preferred_peer=preferred_peer
        )
        result['slam_graph'] = self._graph_slam.payload()
        result['slam_status'] = self._graph_slam.diagnostics()
        return result


class RedDrone(DroneAbstract):
    """Place-mode drone: blue general autonomy + red placement/submission duty."""

    _supports_blue_visual_overlay = True
    BLUE_CELL_SIZE = 12.5
    BLUE_MAPPING_INTERVAL = 2

    # V10 global bomb-site planner.  The original V10 mission kept placing until
    # ~95% of the hard horizon; this host keeps its existing ~60% placement
    # window.  Scale only the plan timing into that unchanged window.
    V10_ORIGINAL_PRIMARY_RATIO = .95
    GLOBAL_PLAN_MIN_RATIO = .28
    GLOBAL_PLAN_FORCE_RATIO = .45
    GLOBAL_PLAN_MIN_COVERAGE = .80
    CENTER_EXPLORATION_AREA_RATIO = 0.5
    GLOBAL_TASK_STALL = 45
    GLOBAL_PLACE_TOLERANCE = 32.0
    CONTACT_ARRIVAL = 35.0  # single handoff/control arrival radius

    # Finished drones occupy stationary peripheral rendezvous slots.
    # Circle members have first map-submission priority at the deadline.
    RENDEZVOUS_RING_RADIUS = 195.0  # 8-member ideal ring: adjacent chord < 150 px

    # Deadline priority: completed finish-circle members, then connected
    # completed outside members, then emergency submission by any candidate.
    EMERGENCY_SUBMISSION_SECONDS = 5.0
    CIRCLE_SUBMISSION_LEAD_SECONDS = 0.5
    OUTSIDE_SUBMISSION_LEAD_SECONDS = 0.25
    BOMB_OBSERVATION_MERGE_DISTANCE = 24.0

    # Mission schedule shared by MissionManager and the crossing scheduler.
    EXPLORATION_FRACTION = .60

    def __init__(self, identifier=None, misc_data=None, **kwargs):
        super().__init__(identifier=identifier, misc_data=misc_data,
                         display_lidar_graph=False, **kwargs)
        if self.size_area is None:
            raise ValueError("RedDrone needs the public map dimensions")

        self._id = int(self.identifier or 0)
        self._team_size = int(getattr(misc_data, "number_drones", None) or 1)
        self._max_steps = int(getattr(misc_data, "max_timestep_limit", None) or 2000)
        self._wall_limit = getattr(misc_data, "max_walltime_limit", None)

        config = {
            "cell_size": self.BLUE_CELL_SIZE,
            "empty_speed": 9.0,
            "loaded_speed": 7.0,
            "mapping_interval": self.BLUE_MAPPING_INTERVAL,
            "decision_interval": 65,
            "replan_interval": 18,
            "peer_ttl": 15,
            "lease_steps": 90,
            "max_steps": self._max_steps,
            "walltime_limit": self._wall_limit,
        }
        self.brain = _RedBlueController(
            self._id, self.size_area, self._team_size, config, policy=None
        )
        # Exploration targets are assigned to disjoint areas: drone 0 owns the
        # centered rectangle containing 50% of map area; the other drones own
        # its complement. Bomb-site missions remain global and are not restricted.
        center_scale = math.sqrt(self.CENTER_EXPLORATION_AREA_RATIO)
        half_width = float(self.size_area[0]) * center_scale / 2.0
        half_height = float(self.size_area[1]) * center_scale / 2.0
        self.brain.grid.candidate_region = (
            -half_width, -half_height, half_width, half_height, self._id == 0
        )
        if self._team_size == 8:
            # Eight equal-area responsibility rectangles; these are preferred
            # goals only. Navigation and cross-region recovery remain global.
            self.brain.grid.exploration_region = balanced_exploration_region(
                self.size_area, self._id)
            self.brain.grid.candidate_region = None

        # Ring drones (1..4) occasionally fly through the middle to the opposite
        # side so they re-enter drone 0's official radio range while it works in
        # the centre.  The probability ramps up with the plan deadline; drone 0
        # itself keeps its centre duty.  Set SWARM_RED_CROSSING=0 to disable.
        cross_start, cross_forced = self._plan_steps()
        self._distributed_deployment = self._team_size >= 8
        if (not self._distributed_deployment
                and os.environ.get("SWARM_RED_CROSSING", "1") != "0"):
            self.brain.crossing = CrossingSchedule(cross_start, cross_forced,
                assembly_step=min(800, cross_forced) if self._team_size >= 8 else cross_forced)
        print("[red-explore-role] " + json.dumps({
            "identifier": self._id,
            "role": ("balanced" if self._team_size == 8 else
                     "center" if self._id == 0 else "outer"),
            "preferred_area_ratio": (.125 if self._team_size == 8 else
                                     self.CENTER_EXPLORATION_AREA_RATIO),
            "exploration_preferred_region": getattr(
                self.brain.grid, 'exploration_region', None),
            "center_bounds_world": [
                round(-half_width, 1), round(-half_height, 1),
                round(half_width, 1), round(half_height, 1),
            ],
            "crossing": {
                "enabled": bool(self.brain.crossing is not None and self._id != 0),
                "start_step": cross_start,
                "forced_step": cross_forced,
            },
        }, ensure_ascii=True))

        self._communication = CommunicationCoordinator(self._id, self._team_size)
        self._group_mission = GroupMissionCoordinator(self._id, self._team_size)
        self._plan_book = MissionPlanBook(self._id, self._team_size)
        self._group_plan_last_mask = 0
        self._meeting_cache_step = -10**9
        self._meeting_cache_goal = None
        self._last_contact_mode = None
        self._comm_sync_started = -1
        self._comm_sync_retry_at = 0
        self._comm_sync_direct_since = None
        self._comm_last_leader_contact = -10**9
        self._comm_transit_goal = None

        # Red-only mission responsibilities.
        self._mission = MissionManager(
            self._id, self._max_steps, team_size=self._team_size,
            initial_delay=90,
        )
        self._global_bomb_planner = GlobalBombMissionPlanner(
            self.size_area, self._team_size,
            resolution=self.brain.red_map.mapper.settings.resolution,
            support_threshold=self.brain.red_map.mapper.settings.support_threshold,
            navigation_preinflated=True,
        )
        self.brain.thickwall = self._global_bomb_planner.thickwall
        self._global_bomb_plan = None
        self._global_bomb_epoch = 0
        self._global_bomb_last_plan_attempt = -10**9
        self._global_plan_check_step = -10**9
        self._global_plan_light_step = -10**9
        self._coverage_gate_entered = False
        self._assembly_started = None
        self._fleet_snapshot = FleetSnapshot(self._id, self._team_size)
        self._fleet_snapshot_last_log = -10**9
        self._global_plan_last_cost_s = 0.0
        self._global_plan_snapshot_info = None
        self._plan_schedule = SchedulePolicy(
            explore_interval=max(150, int(config["decision_interval"])),
            max_steps=self._max_steps, wall_limit=self._wall_limit)
        # Use the same measured wall-clock sampler as the navigation stack.
        self._plan_schedule.clock = self.brain._wall_clock
        self._replacement = None
        self._attempted_bomb_target = None
        self._global_bomb_task = None
        self._checked_reservations = None
        self._global_bomb_task_last_progress = -1
        self._global_bomb_task_last_position = None
        self._global_bomb_failed = set()
        self._global_bomb_rejected_positions = []
        self._placement_ledger = PlacementLedger(self._id, self._team_size)
        self._observed_bomb_positions = []
        self._global_bomb_initial_inventory = None
        # Deployment escape is not a second navigator.  It only continues one
        # recently measured clear direction for a short distance after place_bomb,
        # then hands control straight back to the blue A*/track/shield stack.
        self._deployment_escape = DeploymentEscape()
        self._finish_ring_goal = None
        self._fleet_finish = FleetFinishCoordinator(
            self._id, self._team_size, self.size_area)

        self._election = SubmissionElection(self._id, self._team_size)
        self._election_coverage = 0.0
        self._submitted = False
        self._outgoing = None
        self._control_durations = deque(maxlen=8192)
        self._support_cache_step = -1000
        self._support_cache = None
        self._disposal_bbox = None

        # Blue GUI trajectory/path overlay state.
        self._visual_enabled = False
        self._visual_paths = True
        self._visual_trails = True
        self._visual_transform = ((0.0, 0.0), 1.0,
                                  (self.size_area[0] / 2, self.size_area[1] / 2))
        self._visual_history = deque(maxlen=1200)
        self._visual_label = None

    # ------------------------------------------------------------------
    # Sensor / blue stack adapter
    # ------------------------------------------------------------------

    def _blue_observation(self, frame):
        detections = [
            blue.Detection(item.entity_type, float(item.distance), float(item.angle), bool(item.grasped))
            for item in frame.semantic
        ]
        messages = [message for _, message in self.communicator.received_messages]
        return blue.Observation(
            t=int(frame.step), gps=frame.gps, compass=frame.compass,
            odom=frame.odometry, lidar=frame.lidar, angles=frame.ray_angles,
            detections=detections, messages=messages,
            loaded=False, health=float(frame.health if frame.health is not None else self.drone_health),
            reward=float(self.reward), comm_ok=not self.communicator_is_disabled(),
            walltime=float(frame.walltime),
        )

    def _peer_red_states(self):
        states = []
        for _, message in self.communicator.received_messages:
            if isinstance(message, dict) and message.get("protocol") == "red-blue-v1":
                states.append(message)
        return states

    def _red_fused_coverage(self):
        """Observed fraction of the actual fine red map held by this submitter."""
        red_map = self.brain.red_map
        return red_map.fusion.coverage(red_map.mapper)

    def _pixel_support(self, step=None):
        step = int(self.elapsed_timestep if step is None else step)
        if self._support_cache is not None and step - self._support_cache_step < 8:
            return self._support_cache
        import cv2
        width, height = map(int, self.size_area)
        support = cv2.resize(
            np.asarray(self.brain.grid.logodds, dtype=np.float32),
            (width, height), interpolation=cv2.INTER_NEAREST,
        )
        # Blue grid row 0 is world -Y; scorer row 0 is world +Y.
        support = np.flipud(support).copy()
        self._support_cache = support
        self._support_cache_step = step
        return support

    def _red_submission_support(self):
        return np.asarray(self.brain.red_map.submission_support(), dtype=np.float32)

    # ------------------------------------------------------------------
    # Red-only placement duty
    # ------------------------------------------------------------------

    def _global_navigation_grid(self):
        """Same observed/free, inflated blue A* cells used by probing and bombs."""
        return self._global_bomb_planner.thickwall.navigation_grid(self.brain.grid)

    def _global_inventory_snapshot(self, frame, peer_states):
        initial = self._global_bomb_initial_inventory
        if initial is None and isinstance(frame.inventory, (int, np.integer)) and frame.inventory >= 0:
            initial = self._global_bomb_initial_inventory = int(frame.inventory)
        default = max(0, int(initial or 0))
        result = {identifier: default for identifier in range(self._team_size)}
        stamps = {}
        if isinstance(frame.inventory, (int, np.integer)) and frame.inventory >= 0:
            result[self._id] = int(frame.inventory)
            stamps[self._id] = int(frame.step)
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            try:
                identifier = int(state["identifier"])
                stamp = int(state["step"])
                inventory = state.get("inventory")
            except (KeyError, TypeError, ValueError):
                continue
            if (0 <= identifier < self._team_size and frame.step - 24 <= stamp <= frame.step
                    and isinstance(inventory, (int, np.integer)) and inventory >= 0
                    and stamp > stamps.get(identifier, -1)):
                result[identifier] = int(inventory)
                stamps[identifier] = stamp
        return result

    def _adopt_global_plan(self, peer_states, frame=None):
        """Merge received immutable missions without reverting completed work.

        Each issuer's latest plan remains in a bounded gossip book. A drone
        executes at most one mission at a time, preferring a larger fused radio
        group when it has executable *own* sites. Other owners need not switch
        in lockstep, so a meeting never cancels every ongoing placement.
        """
        planner = self._global_bomb_planner
        packets = []
        if self._global_bomb_plan is not None:
            packets.append(self._global_bomb_plan)
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            if isinstance(state.get('bomb_plan'), dict):
                packets.append(state['bomb_plan'])
            if isinstance(state.get('bomb_plans'), (list, tuple)):
                packets.extend(state['bomb_plans'][:self._team_size])
        self._plan_book.receive(packets, planner, self._plan_schedule.viable)
        if getattr(self, '_distributed_deployment', False):
            # Peer plans are conflict information; each carrier keeps its own duty.
            return
        inventory = getattr(frame, 'inventory', None)
        if type(inventory) is not int:
            inventory = 2
        chosen = self._plan_book.select(
            self._global_bomb_plan, planner, peer_states,
            self._mission.success_positions, self._mission.completed_sites,
            inventory, pending=self._mission.pending is not None,
            failed=self._global_bomb_failed)
        current = self._global_bomb_plan
        if chosen is not None and (current is None or
                (chosen['source'], chosen['epoch'], chosen['step'], chosen['digest']) !=
                (current['source'], current['epoch'], current['step'], current['digest'])):
            self._global_bomb_plan = chosen
            planner.stats['adopted_packets'] += 1
            self._global_bomb_task = None
            self._global_bomb_failed.clear()
            self._replacement = None
            self.brain.thickwall_probe = False
            print('[red-plan-adopt] ' + json.dumps({
                'step': getattr(frame, 'step', None), 'identifier': self._id,
                'source': int(chosen['source']),
                'member_mask': chosen.get('member_mask'),
                'digest': chosen['digest'],
            }, ensure_ascii=True))

    def _global_explorable_mask(self, nav_grid):
        """Exclude the semantically observed non-explorable disposal centre."""
        nav = np.asarray(nav_grid)
        planner = self._global_bomb_planner
        width, height = map(int, self.size_area)
        resolution = int(planner.resolution)
        rr, cc = np.indices(nav.shape)
        x0, x1 = cc * resolution, np.minimum((cc + 1) * resolution, width)
        y0, y1 = rr * resolution, np.minimum((rr + 1) * resolution, height)
        world_x = (x0 + x1) / 2.0 - width / 2.0
        world_y = height / 2.0 - (y0 + y1) / 2.0
        grid = self.brain.grid
        blue_col = np.floor((world_x + width / 2.0) / grid.cell).astype(int)
        blue_row = np.floor((world_y + height / 2.0) / grid.cell).astype(int)
        blue_col = np.clip(blue_col, 0, grid.shape[1] - 1)
        blue_row = np.clip(blue_row, 0, grid.shape[0] - 1)
        return ~grid.disposal_mask()[blue_row, blue_col]

    def _global_known_fraction(self, nav_grid):
        """Share of explorable coarse cells the fleet has resolved."""
        nav = np.asarray(nav_grid)
        if not nav.size:
            return 0.0
        explorable = self._global_explorable_mask(nav)
        return (float(np.mean((nav != -1)[explorable]))
                if np.any(explorable) else 0.)

    def _fleet_placements(self, peer_states):
        # Owner/ordinal are known only for confirmed radio or local placements.
        # A semantic BOMB sighting can still suppress duplicate site coverage.
        confirmed = self._placement_ledger.positions()
        return confirmed + tuple(
            point for point in getattr(self, '_observed_bomb_positions', ())
            if all(math.dist(point, old) > self.BOMB_OBSERVATION_MERGE_DISTANCE
                   for old in confirmed)
        )

    def _observe_visible_bombs(self, frame):
        """Record newly sighted ungrasped bomb locations without inventing owners."""
        if not self.brain.ekf.initialized:
            return ()
        pose = self.brain.ekf.x
        confirmed = self._placement_ledger.positions()
        novel = []
        for detection in frame.semantic:
            if detection.entity_type != 'BOMB' or detection.grasped:
                continue
            bearing = float(pose[2]) + detection.angle
            # Semantic ranges terminate at the bomb's surface (radius 12px).
            distance = detection.distance + 12.0
            point = (float(pose[0] + distance * math.cos(bearing)),
                     float(pose[1] + distance * math.sin(bearing)))
            if any(math.dist(point, old) <= self.BOMB_OBSERVATION_MERGE_DISTANCE
                   for old in (*confirmed, *self._observed_bomb_positions)):
                continue
            self._observed_bomb_positions.append(point)
            novel.append(point)
        return tuple(novel)

    def _fleet_positions(self, frame, peer_states):
        """Current fleet positions for travel-aware site ownership."""
        positions = {}
        stamps = {}
        if self.brain.ekf.initialized:
            positions[self._id] = tuple(map(float, self.brain.ekf.x[:2]))
            stamps[self._id] = int(frame.step)
        for state in peer_states:
            try:
                identifier = int(state["identifier"])
                stamp = int(state["step"])
                point = state["p"]
            except (KeyError, TypeError, ValueError):
                continue
            if not (0 <= identifier < self._team_size
                    and frame.step - 24 <= stamp <= frame.step
                    and isinstance(point, (list, tuple)) and len(point) == 2):
                continue
            try:
                values = tuple(map(float, point))
            except (TypeError, ValueError, OverflowError):
                continue
            if (all(math.isfinite(value) for value in values)
                    and stamp > stamps.get(identifier, -1)):
                positions[identifier] = values
                stamps[identifier] = stamp
        return positions

    def _sun_geometry(self):
        """Disposal hub centre in map pixels (public semantics only).

        The accumulated world-space semantic extent covers the whole hub, while
        the mapper's fine bbox follows whatever surfaces have been hit so far
        and can sit on one edge of the red zone.
        """
        width, height = map(int, self.size_area)
        if self._disposal_bbox is not None:
            x0, y0, x1, y1 = map(float, self._disposal_bbox)
            left, right = x0 + width / 2.0, x1 + width / 2.0
            top, bottom = height / 2.0 - y1, height / 2.0 - y0
        else:
            bbox = self.brain.red_map.mapper.disposal_bbox
            if bbox is None:
                return None
            left, top, right, bottom = map(float, bbox)
        col = (left + right - 1.0) / 2.0
        row = (top + bottom - 1.0) / 2.0
        return (col, row)

    def _disposal_planning_bbox(self):
        """Measured disposal footprint in fine map pixels; never map truth."""
        bbox = self._disposal_bbox
        if bbox is not None:
            x0, y0, x1, y1 = map(float, bbox)
            width, height = map(float, self.size_area)
            return (x0 + width / 2, height / 2 - y1,
                    x1 + width / 2, height / 2 - y0)
        return self.brain.red_map.mapper.disposal_bbox

    def _plan_steps(self):
        """Return ``(plan window opens, forced plan)`` in simulation steps.

        MissionManager derives its primary step from the same exploration
        fraction, so this stays in sync without depending on the mission object
        (it is also needed during ``__init__`` before the mission exists).
        """
        hard = max(1, int(self._max_steps) - 1)
        primary = min(max(1, int(self._max_steps) - 4),
                      int(self._max_steps * self.EXPLORATION_FRACTION))
        scale = primary / max(1.0, self.V10_ORIGINAL_PRIMARY_RATIO * hard)
        return (int(self.GLOBAL_PLAN_MIN_RATIO * hard * scale),
                int(self.GLOBAL_PLAN_FORCE_RATIO * hard * scale))

    def _estimate_plan_routes(self, start, end):
        """Estimate travel on observed occupancy, not simulator wall truth.

        A partial/unreachable path remains uncertain.  Never report a straight
        line through a known obstacle as an observed navigable route.
        """
        a = np.asarray(start, dtype=float)
        b = np.asarray(end, dtype=float)
        try:
            path = self.brain.grid.astar(a, b, False, limit=3000,
                                         allow_narrow=False)
        except (ValueError, IndexError):
            path = None
        if not path:
            return None
        previous = a
        length = 0.0
        for waypoint in path:
            point = np.asarray(waypoint, dtype=float)
            length += float(np.linalg.norm(point - previous))
            previous = point
        gap = float(np.linalg.norm(previous - b))
        verified = gap <= self.GLOBAL_PLACE_TOLERANCE
        return (length + gap, verified)

    def _maybe_build_global_plan(self, frame, peer_states):
        """Release on sensor coverage or after bounded assembly/map exchange.

        Eight-drone assembly starts ahead of the historical forced deadline.
        After its exchange dwell, received majority or measured execution
        pressure permits release without interpreting true fleet trajectory
        exploration as onboard known-map coverage.
        """
        if getattr(self, '_distributed_deployment', False):
            self._adopt_global_plan(peer_states, frame)
            return maybe_build_local_plan(self, frame, peer_states)
        self._adopt_global_plan(peer_states, frame)
        crossing = self.brain.crossing
        if crossing is not None and self._team_size >= 8:
            # Slow machines may run out of wall time before the planned step deadline. Each
            # carrier independently uses its actual elapsed clock to join.
            if (self._plan_schedule.clock.ready and self._wall_limit is not None
                    and frame.walltime >= .42 * self._wall_limit):
                crossing.assembly_step = min(crossing.assembly_step, int(frame.step))
            if frame.step >= crossing.assembly_step and self._assembly_started is None:
                self._assembly_started = int(frame.step)
                print('[red-assembly] ' + json.dumps(dict(
                    step=int(frame.step), identifier=self._id,
                    event='early_map_exchange', walltime=round(frame.walltime, 2)),
                    ensure_ascii=True))
        if self._global_bomb_plan is not None:
            self.brain.thickwall_probe = False
            return
        policy = self._plan_schedule
        step = int(frame.step)
        _, scheduled_forced = self._plan_steps()
        crossing = self.brain.crossing
        forced = crossing.forced_step if crossing is not None else scheduled_forced
        group_fallback = self._id != 0 and step >= forced
        if self._id != 0 and (not group_fallback or
                              self._group_mission.leader != self._id):
            return

        # A cheap coverage check can discover the threshold while the costly
        # site-search planner is still CPU-throttled. It never generates an
        # advance plan before a release condition, even with an unmeasured clock.
        early_release = (self._team_size >= 8 and policy.assembly_release(
            step, self._assembly_started, frame.walltime,
            members=len(self._group_mission.members),
            quorum=assembly_quorum(self._team_size),
            map_diagonal=math.hypot(*self.size_area), max_steps=self._max_steps))
        forced_now = step >= forced

        assembly_edge = self._global_plan_check_step < forced <= step
        group_mask = self._group_mission.mask
        majority_arrival = (group_fallback and
                            len(self._group_mission.members) >= assembly_quorum(self._team_size)
                            and self._group_plan_last_mask != group_mask)
        if not group_fallback:
            probe_interval = max(1, policy.explore_interval // 6)
            if (not forced_now and not early_release and
                    step - self._global_plan_light_step < probe_interval):
                return
            self._global_plan_light_step = step
            nav_grid = self._global_navigation_grid()
            known = self._global_known_fraction(nav_grid)
            ready = policy.coverage_ready(known, self.GLOBAL_PLAN_MIN_COVERAGE)
            first_ready = ready and not self._coverage_gate_entered
            self._coverage_gate_entered = ready
            if not (ready or forced_now or early_release):
                return
        else:
            nav_grid = None
            known = None
            first_ready = False

        # Ask each carrier for a position/inventory sampled after this request.
        # Wait for current responses, with a bounded extension of map exchange.
        snapshot = getattr(self, '_fleet_snapshot', None)
        snapshot_info = None
        if snapshot is not None and self._id == 0 and self._team_size >= 8:
            if snapshot.active_request(step) is None:
                snapshot.start(step)
            snapshot_info = snapshot.summary(step)
            available = policy.clock.available_steps(
                step, self._max_steps, frame.walltime, self._wall_limit)
            wall_left = (math.inf if self._wall_limit is None else
                         self._wall_limit - frame.walltime)
            request_step = snapshot_info['request_step']
            wait_until = max(request_step + 96,
                             (self._assembly_started or request_step) + 192)
            wait = (bool(snapshot_info['missing']) and not forced_now
                    and step < wait_until and wall_left > 30
                    and (not policy.clock.ready or available > 500))
            if step - self._fleet_snapshot_last_log >= 24 or not wait:
                print('[fleet-gather] ' + json.dumps(dict(
                    step=step, event='wait' if wait else 'release',
                    deadline=wait_until, forced=forced_now,
                    wall_remaining=round(wall_left, 2),
                    **snapshot_info)), flush=True)
                self._fleet_snapshot_last_log = step
            if wait:
                return

        # Site search is expensive. The first crossing of the coverage gate (or
        # original forced event) bypasses the CPU budget once; invalid plans
        # are retried at the existing cadence rather than every probe frame.
        cadence = policy.explore_interval
        if self._global_plan_last_cost_s > 0:
            seconds_per_step = policy.clock.sec_per_step()
            if seconds_per_step is not None:
                cadence = max(cadence, int(math.ceil(
                    self._global_plan_last_cost_s / (0.05 * seconds_per_step))))
        if (step - self._global_plan_check_step < cadence
                and not assembly_edge and not majority_arrival
                and not first_ready):
            return
        self._global_plan_check_step = step
        self._group_plan_last_mask = group_mask
        if nav_grid is None:
            nav_grid = self._global_navigation_grid()
            known = self._global_known_fraction(nav_grid)
        # An invalid/empty map is evidence to continue exploring, not a plan
        # to broadcast and acknowledge. Fast skip avoids expensive planning.
        support = self._red_submission_support()
        support, _, _ = self.brain.red_map.mapper.suppress_disposal_support(support)
        source_count = len(self.brain.red_map.fusion.summary().get("sources", ()))
        measured_walls = int(np.count_nonzero(support >= self.brain.red_map.support_threshold))
        if measured_walls == 0:
            print("[red-plan-schedule] " + json.dumps({
                "step": step, "event": "gather_map", "known": round(known, 4),
                "sources": source_count, "wall_pixels": 0,
            }, ensure_ascii=True))
            return
        inventories = self._global_inventory_snapshot(frame, peer_states)
        if group_fallback:
            members = set(self._group_mission.members)
            # In mandatory assembly, independently connected members may
            # publish without drone 0. Absent carriers only get optional
            # backup sites, never fictitious primary placements.
            absent = [i for i in range(self._team_size) if i not in members]
            for identifier in absent:
                inventories[identifier] = 0
            backup_capacity = max(0, int(self._global_bomb_initial_inventory or 2))
            backup_owners = ([i for i in absent for _ in range(backup_capacity)]
                             + sorted(members))
        else:
            # Ordinary exploration still uses the original drone-0 fleet
            # mission (all owners) rather than a premature local group plan.
            members = set(range(self._team_size))
            backup_owners = []
        desired_count = int(sum(max(0, int(v)) for v in inventories.values()))
        if desired_count <= 0:
            return
        placements = self._fleet_placements(peer_states)
        positions = self._fleet_positions(frame, peer_states)
        started = time.perf_counter()
        sun = self._sun_geometry()
        build_options = dict(step=step, source=self._id,
                             epoch=self._global_bomb_epoch + 1,
                             sun=sun, disposal_bbox=self._disposal_planning_bbox(),
                             inventories=inventories,
                             placements=placements, positions=positions)
        if group_fallback:
            build_options.update(member_mask=group_mask,
                                 backup_owners=backup_owners,
                                 reserve_count=max(self._team_size,
                                                   len(backup_owners)))
        candidate = self._global_bomb_planner.build_plan(
            support, nav_grid, desired_count, **build_options)
        self._global_plan_last_cost_s = time.perf_counter() - started
        if not policy.viable(candidate):
            print("[red-plan-schedule] " + json.dumps({
                "step": step, "event": "no_executable_sites",
                "known": round(known, 4), "wall_pixels": measured_walls,
                "candidates": self._global_bomb_planner.stats.get(
                    "plan_diagnostics", {}).get("candidate_count", 0),
                "plan_ms": round(self._global_plan_last_cost_s * 1000., 1),
            }, ensure_ascii=True))
            return
        build_cost_s = self._global_plan_last_cost_s
        if group_fallback:
            # Preserve V4.1: this replaces waiting at mandatory rendezvous,
            # never an early exploration-period election.
            remaining = policy.clock.available_steps(
                step, self._max_steps, frame.walltime, self._wall_limit)
            timing = policy.estimate_duration(
                candidate, positions, route_length=self._estimate_plan_routes,
                leader_id=self._id, launch_anchor=positions.get(self._id))
            margin = policy.explore_interval + RANGE_COMMUNICATION / policy.slow_speed
            majority = len(self._group_mission.members) >= assembly_quorum(self._team_size)
            urgent = remaining <= timing.slow_steps + margin
            commit = bool(majority or urgent)
            reason = ('assembly_majority' if majority else
                      'assembly_execution_budget' if urgent else
                      'assembly_wait')
        else:
            # No exploration/wall/time-score optimization: a valid plan is
            # published at the coverage crossing, bounded assembly, or forced step.
            commit = True
            reason = ('leader_at_forced_majority' if forced_now and
                      len(self._group_mission.members) >= assembly_quorum(self._team_size)
                      else 'forced_step' if forced_now else
                      'assembly_execution_release' if early_release else 'coverage_threshold')
        decision = dict(commit=commit, reason=reason, step=step,
                        fleet_snapshot=snapshot_info,
                        known=round(known, 4), coverage_gate=self.GLOBAL_PLAN_MIN_COVERAGE,
                        forced_step=int(forced),
                        assembly_step=(crossing.assembly_step if crossing is not None else None),
                        assembly_started=self._assembly_started,
                        available_steps=round(policy.clock.available_steps(
                            step, self._max_steps, frame.walltime, self._wall_limit), 1),
                        members=sorted(members),
                        member_mask=group_mask if group_fallback else None,
                        mode='assembly_fallback' if group_fallback else 'normal_leader',
                        event='commit' if commit else 'explore',
                        wall_pixels=measured_walls,
                        fusion_sources=source_count,
                        plan_ms=round(build_cost_s * 1000., 1))
        self._global_plan_snapshot_info = dict(decision)
        print('[red-plan-schedule] ' + json.dumps(decision, ensure_ascii=True))
        if not commit:
            return
        # Evaluation-only snapshot. Uses the same sensor-derived inputs as the
        # candidate planner. Hidden simulator/map truth is strictly absent.
        from os import environ
        audit_root = environ.get("SWARM_SITE_AUDIT_DIR")
        if audit_root:
            try:
                from pathlib import Path
                audit_dir = Path(audit_root)
                audit_dir.mkdir(parents=True, exist_ok=True)
                audit_data = getattr(self._global_bomb_planner, "_site_audit", {})
                record = {
                    "schema": "red-site-plan-snapshot/v1", "step": step,
                    "source": self._id, "map_size": list(map(int, self.size_area)),
                    "team_size": int(self._global_bomb_planner.team_size),
                    "resolution": int(self._global_bomb_planner.resolution),
                    "support_threshold": float(self._global_bomb_planner.support_threshold),
                    "navigation_preinflated": bool(self._global_bomb_planner.navigation_preinflated),
                    "blast_radius_ratio": float(self._global_bomb_planner.radius / min(self.size_area)),
                    "sun": None if sun is None else list(map(float, sun)),
                    "disposal_bbox": (None if self._disposal_planning_bbox() is None
                                      else list(map(float, self._disposal_planning_bbox()))),
                    "inventories": {str(k): int(v) for k, v in inventories.items()},
                    "positions": {str(k): list(map(float, v)) for k, v in positions.items()},
                    "placements": [list(map(float, v)) for v in placements],
                    "desired_count": desired_count,
                    "reserve_count": None,
                    "packet": candidate,
                    "scheduler": decision,
                    "audit_candidate_count": len(audit_data.get("candidate_xy", ())),
                }
                arrays = {"wall_support": np.asarray(support, dtype=np.float32),
                          "nav_grid": np.asarray(nav_grid, dtype=np.int8),
                          "meta_json": np.array(json.dumps(record, ensure_ascii=False))}
                for key in ("candidate_xy", "initial_gains", "blue_roundtrip",
                            "blue_narrow", "blue_unknown", "blue_loaded_detour",
                            "blue_local_pinch", "blue_difficulty",
                            "blue_loaded_verified", "selected_xy",
                            "selected_blue_base", "selected_blue_marginal"):
                    if key in audit_data and audit_data[key] is not None:
                        arrays[key] = audit_data[key]
                dest = audit_dir / f"site_plan_step{step:05d}_src{self._id}_{time.time_ns()}.npz"
                np.savez_compressed(dest, **arrays)
                print("[red-site-audit] " + json.dumps({"step": step,
                    "path": str(dest.name), "candidate_count": len(arrays.get("candidate_xy", ())),
                    "bytes": dest.stat().st_size}, ensure_ascii=True))
            except Exception as exc:
                # Audit failure must never change the actual simulation mission.
                print("[red-site-audit] " + json.dumps({"step": step,
                    "error": str(exc)}, ensure_ascii=True))
        # Candidate becomes an immutable mission packet only at commitment.
        self._global_bomb_epoch += 1
        self._global_bomb_plan = candidate
        self._plan_book.receive([candidate], self._global_bomb_planner,
                                self._plan_schedule.viable)
        comm = self._communication
        # Finishing and plan handoff are distinct activities. Keep the former
        # destination unchanged; only the new handoff anchor must be immutable
        # across recipients with different local communication histories.
        meeting = comm.hub[1] if comm.hub is not None else comm.home
        if meeting is not None:
            self._global_bomb_plan["finish_rendezvous"] = tuple(meeting)
        self._global_bomb_plan["handoff_rendezvous"] = tuple(
            map(float, self._meeting_point()))
        self._replacement = None
        self.brain.thickwall_probe = False
        width, height = map(int, self.size_area)
        plan_sites = [
            {"index": int(site[0]),
             "px": [round(float(site[1]) + width / 2, 1),
                    round(height / 2 - float(site[2]), 1)],
             "gain": round(float(site[3]), 2),
             "owner": int(site[4]), "primary": bool(site[5])}
            for site in candidate.get("sites", ())
        ]
        print("[red-plan] " + json.dumps({
            "step": step, "source": self._id,
            "epoch": int(self._global_bomb_epoch),
            "digest": candidate.get("digest"),
            "desired_count": desired_count,
            "placed_count": len(placements),
            "primary_count": int(candidate.get("primary_count", 0)),
            "readiness": dict(decision),
            "diagnostics": self._global_bomb_planner.stats.get("plan_diagnostics", {}),
            "sites": plan_sites,
        }, ensure_ascii=True))

    def _retire_bomb_target(self, target):
        """Retire an executable target without counting it as a detonation."""
        if isinstance(target, dict):
            site, point = int(target['site']), target['position']
        else:
            site, point = int(target[0]), (target[1], target[2])
        if site >= 0:
            self._global_bomb_failed.add(site)
        position = (float(point[0]), float(point[1]))
        if all(math.dist(position, old) >= self._global_bomb_planner.MIN_SITE_SEPARATION
               for old in self._global_bomb_rejected_positions):
            self._global_bomb_rejected_positions.append(position)
        self._global_bomb_task = None
        self._replacement = None
        self.brain.path = []
        self.brain.goal = None

    def _handle_new_placements(self, frame, peer_states, new_events,
                               observed_positions=()):
        """Reconsider an affected target once per new radio or visual bomb fact."""
        # The 4-tuple shape is only for the ROI gain checker; semantic sightings
        # are not inserted into PlacementLedger or advertised as owned events.
        events = tuple(new_events) + tuple(
            (None, None, *position) for position in observed_positions)
        record = self._global_bomb_task or self._replacement
        if record is None or not events or self._mission.pending is not None:
            return
        point = record['position'] if isinstance(record, dict) else record[1:3]
        tolerance = self._global_bomb_planner.SITE_FULFILLED_TOLERANCE
        close = any(math.dist(point, event[2:4]) <= tolerance for event in events)
        if not close and not self._global_bomb_planner.significant_new_placement_loss(
                point, events, self._fleet_placements(peer_states)):
            return
        self._retire_bomb_target(record)
        self._replacement = self._replacement_site(
            frame, peer_states, self._fleet_placements(peer_states),
            from_point=tuple(map(float, self.brain.ekf.x[:2])),
            prefer_near=True, excluded=(point,),
        )
        print('[red-placement-retarget] ' + json.dumps({
            'step': int(frame.step), 'identifier': self._id,
            'reason': ('observed_bomb' if observed_positions else 'confirmed_peer_placement'),
            'replacement': None if self._replacement is None else int(self._replacement[0]),
        }), flush=True)

    def _retarget_for_reservations(self, frame, peer_states, record, placements):
        """Check new peer reservations once per target/claim set, not per frame."""
        if not getattr(self, '_distributed_deployment', False):
            return False
        planner = self._global_bomb_planner
        claims = _claims(peer_states, self._id, int(frame.step),
                         self._plan_book.plans.values(), placements,
                         planner.SITE_FULFILLED_TOLERANCE,
                         self._fleet_finish.done_mask)
        key = (tuple(record[:3]), tuple(claims))
        if key == self._checked_reservations:
            return False
        self._checked_reservations = key
        conflict = any(math.dist(record[1:3], point) <= planner.SITE_FULFILLED_TOLERANCE
                       for point in claims)
        if not conflict and (not claims or not planner.significant_new_placement_loss(
                record[1:3], ((-1, -1, *point) for point in claims), placements)):
            return False
        replacement = self._replacement_site(
            frame, peer_states, placements,
            from_point=tuple(map(float, self.brain.ekf.x[:2])),
            prefer_near=True, excluded=(record[1:3],))
        if replacement is None:
            return False
        self._retire_bomb_target(record)
        self._replacement = replacement
        # The alternative was already ranked with these claims excluded.
        self._checked_reservations = (tuple(replacement[:3]), tuple(claims))
        print('[red-placement-retarget] ' + json.dumps({
            'step': int(frame.step), 'identifier': self._id,
            'reason': 'higher_priority_reservation',
            'replacement': int(replacement[0]),
        }), flush=True)
        return True

    def _update_global_bomb_target(self, frame, peer_states):
        if self._mission.pending is not None:
            return None
        packet = self._global_bomb_plan
        if packet is None or not isinstance(frame.inventory, int) or frame.inventory <= 0:
            self._global_bomb_task = None
            self._replacement = None
            return None
        placements = self._fleet_placements(peer_states)
        record = self._replacement
        rejected = self._global_bomb_rejected_positions
        if record is not None and (self._global_bomb_planner.site_fulfilled(
                record, placements) or any(math.dist(record[1:3], p) <
                self._global_bomb_planner.MIN_SITE_SEPARATION for p in rejected)):
            self._replacement = record = None
        if record is None:
            # Confirmed site ids belong to a particular plan digest. Coordinates
            # still suppress duplicate targets across later replans.
            failed = set(self._global_bomb_failed)
            failed.update(site for digest, site in getattr(
                self._mission, "completed_sites", ()) if digest == packet.get("digest"))
            failed.update(int(site[0]) for site in packet['sites'] if any(
                math.dist(site[1:3], old) < self._global_bomb_planner.MIN_SITE_SEPARATION
                for old in rejected))
            record = self._global_bomb_planner.choose_site(
                packet, self._id, peer_states, placements, failed,
            )
        if record is None:
            self._global_bomb_task = None
            return None
        if (getattr(self, '_distributed_deployment', False) and
                self._retarget_for_reservations(frame, peer_states, record, placements)):
            return None
        position = tuple(map(float, self.brain.ekf.x[:2]))
        if self._global_bomb_task is None or self._global_bomb_task[:3] != record[:3]:
            self._global_bomb_task = record
            self._global_bomb_task_last_progress = int(frame.step)
            self._global_bomb_task_last_position = position
        from .navigation_execution import TaskProgress, remaining_distance, route_steps
        key = tuple(record[:3])
        progress = getattr(self, '_task_progress', None)
        if progress is None or progress.key != key:
            self._task_progress = progress = TaskProgress(key, frame.step, position)
            progress.started_walltime = getattr(frame, 'walltime', None)
        same_route = (getattr(self.brain, 'goal', None) is not None and
                      np.linalg.norm(np.asarray(self.brain.goal)-record[1:3]) <= 8.)
        remaining = (remaining_distance(position, self.brain.path)
                     if same_route and getattr(self.brain, 'path', None) else None)
        progress.observe(frame.step, position, remaining, getattr(self.brain, 'last_plan', None))
        reason = progress.failure(frame.step)
        near = math.dist(position, record[1:3]) <= self.GLOBAL_PLACE_TOLERANCE
        if reason and not near:
            if reason == 'no_progress' and progress.recoveries < 1:
                progress.recoveries += 1
                progress.last_motion = progress.last_progress = progress.last_best = frame.step
                self._repair_execution_route(record[1:3], reason)
            else:
                self._retire_bomb_target(record)
                self._replacement = self._replacement_site(frame, peer_states, placements, prefer_near=True)
                print('[red-navigation-retarget] ' + json.dumps(dict(
                    identifier=self._id, step=frame.step, reason=reason,
                    age=frame.step-progress.started, remaining=remaining)), flush=True)
                return None
        # Use the observed execution clock and route length, never a straight
        # line through walls. Do not discard a task unless a feasible backup exists.
        wall_limit = getattr(self, '_wall_limit', None)
        close_deadline = (wall_limit is None or
                          wall_limit-getattr(frame, 'walltime', 0.) <= max(20., .25*wall_limit))
        if getattr(self, '_deadline_inventory', None) != frame.inventory:
            self._deadline_inventory, self._deadline_switches = frame.inventory, 0
        if (close_deadline and not near and remaining is not None
                and self._deadline_switches < 1 and hasattr(self.brain, 'remaining_steps')
                and frame.step-getattr(self, '_deadline_check_at', -1000) >= 36):
            self._deadline_check_at = frame.step
            available = max(0., self.brain.remaining_steps()-30.)
            policy = getattr(self, '_plan_schedule', None)
            sec = policy.clock.sec_per_step() if policy is not None else None
            if sec:
                available = max(0., available-self.EMERGENCY_SUBMISSION_SECONDS/sec)
            if route_steps(remaining) > available:
                budget = max(0., (available-20.)*2.464792+32.)
                replacement = self._replacement_site(frame, peer_states, placements,
                    prefer_near=True, excluded=(record[1:3],), max_travel_distance=budget)
                if replacement is not None:
                    self._deadline_switches += 1
                    self._retire_bomb_target(record)
                    self._replacement = replacement
                    print('[red-navigation-retarget] ' + json.dumps(dict(
                        identifier=self._id, step=frame.step, reason='deadline_route',
                        remaining=remaining, available_steps=available,
                        replacement_gain=float(replacement[3]))), flush=True)
                    return None
        return {
            "site": int(record[0]),
            "position": (float(record[1]), float(record[2])),
            "gain": float(record[3]),
            "primary": bool(record[5]),
        }

    def _replacement_site(self, frame, peer_states, placements,
                          from_point=None, prefer_near=False, excluded=(), max_travel_distance=None):
        """Recompute the best uncovered site after a failed one.

        The broadcast backup list is scored before any bomb is down, so its
        marginal gain is whatever survives the whole primary plan.  A failure
        therefore has to re-rank against the coverage that actually exists now,
        or the lost site is replaced by an almost worthless one.
        """
        if getattr(self, '_distributed_deployment', False):
            claimed = _claims(peer_states, self._id, int(frame.step),
                              self._plan_book.plans.values(), placements,
                              self._global_bomb_planner.SITE_FULFILLED_TOLERANCE,
                              self._fleet_finish.done_mask)
        else:
            claimed = []
            for state in peer_states:
                mission = state.get("bomb_mission")
                if isinstance(mission, dict):
                    position = mission.get("position")
                    if isinstance(position, (list, tuple)) and len(position) == 2:
                        claimed.append(tuple(map(float, position)))
        support = self._red_submission_support()
        support, _, _ = self.brain.red_map.mapper.suppress_disposal_support(support)
        sun = self._sun_geometry()
        # A legal fine-grid site can still lie across an A* wall.  Only rank
        # sites in the drone's current connected component of the actual A*
        # occupancy map; otherwise a rejected replacement can be reselected
        # on every frame, repeatedly running the expensive gain calculation.
        grid = self.brain.grid
        blocked = grid.blocked(False)
        start = grid.index(self.brain.ekf.x[:2])
        blocked[start] = False
        _, labels = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=4)
        reachable = labels == labels[start]
        nav_grid = self._global_navigation_grid()
        rr, cc = np.indices(nav_grid.shape)
        resolution = self._global_bomb_planner.resolution
        br = np.clip(((self.size_area[1] - (rr + .5) * resolution) / grid.cell).astype(int),
                     0, grid.shape[0] - 1)
        bc = np.clip((((cc + .5) * resolution) / grid.cell).astype(int),
                     0, grid.shape[1] - 1)
        distances = None
        if max_travel_distance is not None:
            from .fleet_assignment import navigation_distance_field
            distances = navigation_distance_field(~blocked, start, grid.cell)[br, bc]
        return self._global_bomb_planner.next_site(
            placements=list(placements) + claimed,
            from_point=(tuple(map(float, self.brain.ekf.x[:2]))
                        if from_point is None else from_point),
            prefer_near=prefer_near,
            reachable_cells=reachable[br, bc],
            wall_support=support,
            nav_grid=nav_grid,
            sun=sun,
            disposal_bbox=self._disposal_planning_bbox(),
            excluded=tuple(self._global_bomb_rejected_positions) + tuple(excluded),
            travel_distances=distances, max_travel_distance=max_travel_distance,
        )

    def _repair_execution_route(self, goal, reason):
        """A short-lived navigation exclusion; never invent a measured wall."""
        brain, grid = self.brain, self.brain.grid
        p = brain.ekf.x[:2]
        ahead = next((np.asarray(point) for point in brain.path
                      if np.linalg.norm(np.asarray(point)-p) >= 40.), None)
        if ahead is not None and np.linalg.norm(ahead-np.asarray(goal)) > 32.:
            active = [item for item in getattr(grid, '_execution_avoid', ()) if item[2] > brain.t]
            grid._execution_avoid = (active+[(tuple(map(float, ahead)), grid.cell, brain.t+60)])[-4:]
        brain.path = []
        brain.last_plan = -1000
        print('[red-route-repair] ' + json.dumps(dict(identifier=self._id,
            step=brain.t, reason=reason)), flush=True)

    def _command_to_goal(self, goal, stage="RED_PLACE"):
        """Execute every red mission through one footprint-aware route API.

        World waypoints select the route; the shared local tracker uses live
        body-frame Lidar geometry to move through the available free space.
        No narrow-specific stage, forced slowdown, or controller override.
        """
        brain = self.brain
        p = brain.ekf.x[:2]
        goal = np.asarray(goal, dtype=float)
        brain.stage = stage
        brain.option = "EXPLORE"
        brain.grid._stable_trial_step = brain.t
        if brain.goal is None or np.linalg.norm(np.asarray(brain.goal)-goal)>8:
            brain.goal = goal.copy()
            brain.path = []
            brain.last_plan = -1000
            brain._red_route_refined = False
        invalid = False
        if brain.path and stage == 'RED_PLACE':
            from .stable_navigation import execution_exclusions
            exclusion_mask = brain.grid.avoid_mask(p, execution_exclusions(brain.grid))
            mask = brain.grid.blocked(False)
            mask |= exclusion_mask
            mask[brain.grid.index(p)] = False
            # Validate only the physically immediate prefix; distant map updates
            # can wait for the ordinary cadence. Empty/invalid prefixes replan now.
            previous = p
            for point in brain.path:
                if np.linalg.norm(np.asarray(point)-p) < 15.:
                    continue
                clear = (brain.grid.continuous_segment_clear(previous, point) and
                         brain.grid.segment_clear(previous, point, exclusion_mask)
                         if getattr(brain, '_red_route_refined', False) else
                         brain.grid.segment_clear(previous, point, mask))
                if not clear:
                    invalid = True
                    break
                previous = point
                if np.linalg.norm(np.asarray(point)-p) >= 65.:
                    break
            if invalid:
                brain.path = []
        interval = max(1, int(brain.config.get('replan_interval', 18)))
        if (stage in ('COMM_FINISH', 'CENTER_RING') and not brain.path
                and brain.rejected.get(brain.grid.index(goal), -1) > brain.t):
            # A failed rendezvous route has already been rejected for 90 steps.
            # Do not run the same expensive A* every 18 steps while waiting.
            return brain.track(p, False, 0)
        if not brain.path and brain.t - brain.last_plan < interval and not invalid:
            # A previous empty result is on cooldown; do not dereference path[0].
            return brain.track(p, False, 0)
        if (invalid or brain.t - brain.last_plan >= interval):
            planner = (getattr(brain.grid, 'stable_astar', brain.grid.astar)
                       if stage == 'RED_PLACE' else brain.grid.astar)
            brain.grid._stable_trial_identifier = self._id
            brain.path = planner(p,goal,approach=True)
            status = getattr(brain.grid,'last_astar_status','unreachable')
            refined = bool(getattr(brain.grid,'last_refined',False))
            # A search-budget expiry is not proof of unreachable geometry.
            if (stage == 'RED_PLACE' and brain.path
                    and np.linalg.norm(brain.path[-1]-goal)>self.GLOBAL_PLACE_TOLERANCE
                    and status=='limit'
                    and (not np.array_equal(getattr(brain,'_red_budget_goal',None),goal)
                         or brain.t-getattr(brain,'_red_budget_at',-1000)>=90)):
                brain._red_budget_goal,brain._red_budget_at = goal.copy(),brain.t
                from .stable_navigation import execution_exclusions
                candidate=brain.grid.astar(p,goal,limit=12000,approach=True,
                                           avoid=execution_exclusions(brain.grid))
                if candidate and np.linalg.norm(candidate[-1]-goal)<np.linalg.norm(brain.path[-1]-goal):
                    brain.path=candidate
                    status=brain.grid.last_astar_status
                    refined=bool(getattr(brain.grid,'last_refined',False))
            brain._red_route_refined = refined
            brain._red_route_status = status
            brain.last_plan = brain.t
            if not brain.path:
                brain.rejected[brain.grid.index(goal)]=brain.t+90
                return brain.track(p,False,0)
        while len(brain.path)>1 and np.linalg.norm(np.asarray(brain.path[0])-p)<15:
            brain.path.pop(0)
        waypoint=np.asarray(brain.path[0],dtype=float)
        refined=bool(getattr(brain,'_red_route_refined',False))
        from .stable_navigation import execution_exclusions
        exclusion_mask = brain.grid.avoid_mask(p, execution_exclusions(brain.grid))
        mask=None if refined else brain.grid.blocked(False) | exclusion_mask
        for candidate in brain.path[1:12]:
            candidate=np.asarray(candidate,dtype=float)
            if np.linalg.norm(candidate-p)>85:
                break
            clear=(brain.grid.continuous_segment_clear(p,candidate) and
                   brain.grid.segment_clear(p,candidate,exclusion_mask)
                   if refined else brain.grid.segment_clear(p,candidate,mask))
            if not clear:
                break
            waypoint=candidate
        return brain.track(waypoint,False,0)

    # ------------------------------------------------------------------
    # Fleet finishing: stationary rendezvous and completion propagation
    # ------------------------------------------------------------------

    def _nearest_blue_free_goal(self, point, radius_cells=4, max_radius=None):
        """Project a rendezvous/repair point onto the current blue free map."""
        grid = self.brain.grid
        point = np.asarray(point, dtype=float)
        mask = grid.blocked(False)
        center = grid.index(point)
        if not mask[center]:
            return point
        choices = []
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                cell = (center[0] + dy, center[1] + dx)
                if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]):
                    continue
                if mask[cell]:
                    continue
                candidate = grid.point(cell)
                if max_radius is not None and np.linalg.norm(candidate) > max_radius:
                    continue
                choices.append((float(np.linalg.norm(candidate - point)), candidate))
        return min(choices, key=lambda item: item[0])[1] if choices else point

    def _comm_exit_waypoint(self, frame):
        """Pick a persistent exit from observed radio-on samples only."""
        point = self.brain.ekf.x[:2]
        # If this drone deliberately entered a No-Com zone while travelling
        # to a verified radio-on hub, continue across it. Returning to the
        # nearest entry-side safe sample would cause an endless edge ping-pong.
        intent = self._comm_transit_goal
        if intent is not None and self._communication.exit_failed(intent):
            self._comm_transit_goal = intent = None
        candidates = ([intent] if intent is not None else
                      [candidate for candidate in self._communication.candidates(point)
                       if self.brain.rejected.get(self.brain.grid.index(candidate), -1)
                       <= frame.step])
        goal = self._communication.exit_waypoint(point, frame.step, candidates)
        return None if goal is None else np.asarray(goal, dtype=float)

    def _contact_command(self, goal):
        """Being near a radio target is not the same as having radio service."""
        if not self._communication.disabled:
            if np.linalg.norm(self.brain.ekf.x[:2] - goal) <= self.CONTACT_ARRIVAL:
                self._comm_transit_goal = None
                return self.brain.track(self.brain.ekf.x[:2], False, 0)
            self._comm_transit_goal = tuple(map(float, goal))
        stage = "COMM_EXIT" if self._communication.disabled else "COMM_HANDOFF"
        return self._command_to_goal(goal, stage=stage)

    def _meeting_point(self):
        """Use one shared rendezvous rather than each drone's moving local hub.

        The first leader radio-on location is immutable and was observed by
        peers at launch.  It is a reliable fallback after a No-Com outage;
        the moving ``hub`` is only a local navigation hint, not a rendezvous
        agreement.  On normal maps, keep the existing centre assembly.
        """
        comm = self._communication
        packet = self._global_bomb_plan
        if isinstance(packet, dict):
            agreed = comm._point(packet.get('handoff_rendezvous'))
            if agreed is not None:
                return np.asarray(agreed, dtype=float)
        if comm.outage_seen:
            # Every drone starts in the same radio-connected launch cluster.
            # If its leader packet was missed, the earliest local radio-on
            # observation is a geometrically compatible fallback.
            anchor = comm.home if comm.home is not None else (
                comm.safe[0] if comm.safe else None)
            if anchor is not None:
                return np.asarray(anchor, dtype=float)
        point = self.brain.ekf.x[:2]
        cadence = self.brain.config.get('replan_interval', 18)
        if (self._meeting_cache_goal is None or
                self.brain.t - self._meeting_cache_step >= cadence):
            self._meeting_cache_goal = np.asarray(
                center_reachable_goal(self.brain.grid, point), dtype=float)
            self._meeting_cache_step = self.brain.t
        return self._meeting_cache_goal

    def _leader_preplan_meeting(self, frame):
        """Leader joins the same rendezvous that outer drones already follow.

        Departure is based on measured distance and the calibrated slow flight
        speed, rather than on another fixed step or a Map08-specific rule.
        """
        if (self._id != 0 or self._global_bomb_plan is not None
                or self.brain.crossing is None or self._communication.disabled):
            return None
        point = self.brain.ekf.x[:2]
        # Fast lower bound avoids a connectivity scan on every early frame.
        coarse_eta = max(0., float(np.linalg.norm(point)) -
                         self.brain.CROSSING_ARRIVAL) / self._plan_schedule.slow_speed
        if frame.step + coarse_eta < self.brain.crossing.assembly_step:
            return None
        goal = self._meeting_point()
        return goal

    def _handoff_route_length(self, start, end, frame, *, verified=False):
        """Observed A* travel estimate, shared across one existing nav replan cycle.

        A missing route is *not* evidence that a radio rendezvous is feasible.
        For own bomb sites only, Euclidean distance remains an optimistic
        fallback; it cannot by itself earn a contact detour.  Refreshing at the
        navigator's existing cadence avoids running several A* searches on
        every simulation frame.
        """
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        direct = float(np.linalg.norm(end - start))
        if direct < 1.0:
            return direct
        cadence = max(1, int(self.brain.config.get('replan_interval', 18)))
        bucket = int(frame.step) // cadence
        digest = (self._global_bomb_plan or {}).get('digest')
        cache = getattr(self, '_handoff_route_cache', None)
        if (cache is None or cache['bucket'] != bucket
                or cache['digest'] != digest):
            cache = dict(bucket=bucket, digest=digest,
                         origin=np.asarray(self.brain.ekf.x[:2], dtype=float).copy(),
                         lengths={})
            self._handoff_route_cache = cache
        origin = cache['origin']
        is_current = np.linalg.norm(start - self.brain.ekf.x[:2]) < 1.0
        anchor = origin if is_current else start
        key = (tuple(map(float, anchor)), tuple(map(float, end)))
        if key not in cache['lengths']:
            result = self._estimate_plan_routes(anchor, end)
            if result is not None and result[1]:
                cache['lengths'][key] = max(float(np.linalg.norm(end - anchor)),
                                            float(result[0]))
            else:
                cache['lengths'][key] = None
        length = cache['lengths'][key]
        if length is None:
            return None if verified else direct
        if is_current:
            # Smooth adjustment for motion since the last navigation refresh.
            # A physically short movement cannot recreate a new rendezvous.
            length += direct - float(np.linalg.norm(end - origin))
        return max(direct, length)

    def _handoff_mission_value(self, start, sites, delay, remaining, speed,
                               value_for, frame):
        """Value only bombs that fit into the remaining flight-time scenario."""
        total = 0.0
        position = np.asarray(start, dtype=float)
        elapsed = float(delay)
        for site in sites:
            target = np.asarray(site[1:3], dtype=float)
            leg = self._handoff_route_length(position, target, frame)
            elapsed += leg / speed + 2.0  # place command and inventory ACK
            if elapsed <= remaining:
                total += value_for(site)
            position = target
        return total

    def _relay_has_value(self, goal, frame):
        """Compare a *single agreed encounter* against the own-bomb itinerary.

        Missing ACKs are not physical contact opportunities.  The initial
        appointment remains valid while the sole known plan holder approaches
        it, including after the scheduled assembly step (no 220-step cutoff).
        Once the source reaches the actual radio-control radius, it cannot
        create another delivery opportunity by departing and crossing a wider
        decision radius.  With other acknowledged carriers, normal bomb-route
        gossip already propagates the plan; an unseen recipient does not
        justify a second trip to the unchanged launch anchor.
        """
        packet = self._global_bomb_plan
        # Once any elected group publishes, every carrier executes its own
        # bombs and lets normal radio gossip disseminate the plan. Waiting for
        # missing ACKs would reintroduce the old central-leader bottleneck.
        if isinstance(packet, dict) and 'member_mask' in packet:
            return False
        if (not isinstance(packet, dict) or self._communication.all_acknowledged()
                or self._id != int(packet.get('source', 0))):
            return False
        digest = packet.get('digest')
        if not isinstance(digest, str):
            return False
        comm = self._communication
        appointment = np.asarray(self._meeting_point(), dtype=float)
        position = np.asarray(self.brain.ekf.x[:2], dtype=float)
        forced = (self.brain.crossing.forced_step
                  if self.brain.crossing is not None else frame.step)
        # The same actual parking radius is used by _contact_command.  A
        # completed encounter belongs to the plan digest, not to an arbitrary
        # step timeout or a distance-to-anchor value that can flip each frame.
        if (not comm.disabled and frame.step >= forced
                and np.linalg.norm(position - appointment) <= self.CONTACT_ARRIVAL):
            self._handoff_visited_digest = digest
        if getattr(self, '_handoff_visited_digest', None) == digest:
            return False
        # Another carrier is already delivering the identical immutable plan
        # on normal mission routes.  A missing ACK alone provides no evidence
        # that sending its source back to this anchor will contact the missing
        # receiver.  This can be revisited only with a *different* coordinated
        # encounter, which the present wire protocol does not advertise.
        own_bit = 1 << self._id
        if comm.ack_mask & ~own_bit:
            return False

        sites = [site for site in packet.get('sites', ())
                 if len(site) >= 6 and bool(site[5]) and float(site[3]) > 0]
        missing = [s for s in sites if not (comm.ack_mask & (1 << int(s[4])))]
        if not missing:
            return False
        remaining = max(0.0, float(self.brain.remaining_steps()))
        if remaining <= 0.0:
            return False
        # A relay in a radio-dead region requires an observed route out, then
        # an observed path to the *shared* meeting point.  Exiting via a safe
        # sample is not itself evidence that a missing peer will be there.
        target = np.asarray(goal, dtype=float)
        to_target = self._handoff_route_length(position, target, frame,
                                               verified=True)
        if to_target is None:
            return False
        to_appointment = 0.0
        if comm.disabled:
            to_appointment = self._handoff_route_length(
                target, appointment, frame, verified=True)
            if to_appointment is None:
                return False
        # One physical encounter is complete at 35px, not the 60px crossing
        # tolerance used by the unrelated exploration-crossing controller.
        contact_distance = max(0.0, to_target + to_appointment - self.CONTACT_ARRIVAL)
        wall_total = max(1.0, sum(float(s[3]) for s in sites))
        bomb_total = len(sites)
        def value_for(site):
            return 0.20 / bomb_total + 0.20 * float(site[3]) / wall_total

        finished = set(getattr(self._mission, 'completed_sites', ()))
        failed = set(getattr(self, '_global_bomb_failed', ()))
        own = [s for s in sites if int(s[4]) == self._id
               and (digest, int(s[0])) not in finished
               and int(s[0]) not in failed]
        # The simulation inventory is authoritative even if older plan-site
        # completion messages were dropped.
        inventory = getattr(frame, 'inventory', None)
        if type(inventory) is int:
            own = own[:max(0, inventory)]

        opportunity = 0.0
        own_cost = 0.0
        for speed in (self._plan_schedule.typical_speed,
                      self._plan_schedule.slow_speed):
            contact_steps = contact_distance / speed
            wait_steps = (0.0 if comm.disabled else
                          max(0.0, float(forced - frame.step) - contact_steps))
            delivery_steps = contact_steps + wait_steps
            if delivery_steps >= remaining:
                continue
            # Missing owners have a public prearranged assembly; only count
            # tasks *possibly executable after it*. Euclidean travel for
            # remote teammates is explicitly an optimistic bound, never a
            # fabricated probability of contact.
            for owner in sorted({int(s[4]) for s in missing}):
                owner_sites = [s for s in missing if int(s[4]) == owner]
                if owner == self._id:
                    continue
                elapsed = delivery_steps
                previous = appointment
                for site in owner_sites:
                    nxt = np.asarray(site[1:3], dtype=float)
                    elapsed += float(np.linalg.norm(nxt - previous)) / speed + 2.0
                    if elapsed <= remaining:
                        opportunity += value_for(site) / 2.0
                    previous = nxt

            direct = self._handoff_mission_value(
                position, own, 0.0, remaining, speed, value_for, frame)
            via = self._handoff_mission_value(
                appointment, own, delivery_steps, remaining, speed,
                value_for, frame)
            own_cost += max(0.0, direct - via) / 2.0

        # The simulator's 10% time-score weight: detour/assembly has a score
        # cost even if the next bomb remains feasible. Use the same clock units
        # and the official 30% best-time ratio.
        direct_start = (np.asarray(own[0][1:3], dtype=float)
                        if own else position)
        own_route = self._handoff_route_length(position, direct_start, frame)
        via_route = self._handoff_route_length(appointment, direct_start, frame)
        detour = max(0.0, (contact_distance + via_route - own_route)
                     / self._plan_schedule.slow_speed)
        if not comm.disabled:
            detour += max(0.0, float(forced - frame.step)
                          - contact_distance / self._plan_schedule.slow_speed)
        time_cost = (0.10 * detour /
                     max(1.0, (1.0 - 0.30) * self._max_steps))
        return opportunity > own_cost + time_cost

    def _communication_goal(self, frame, own_bombs_done):
        """One contact decision for plan owner and carriers, including No-Com.

        Receiving an executable plan does not make its dissemination complete.
        A carrier can relay it at the same shared radio-confirmed hub until
        the remaining score opportunity favours its own mission instead.
        """
        comm = self._communication
        if self._global_bomb_plan is not None:
            packet = self._global_bomb_plan
            mask = packet.get('member_mask')
            if (type(mask) is int and mask & (1 << self._id)
                    and not comm.disabled and not own_bombs_done):
                count = mask.bit_count()
                # Each hop forwards one red message per control step; a
                # connected tree of N drones needs at most N-1 forward steps
                # and N-1 ACK-return steps. Keep *all* current carriers in
                # radio contact for that measured-protocol propagation bound,
                # not for a fixed 220-step rendezvous or until an absent 0 ACKs.
                group_received = (comm.ack_mask & mask) == mask
                if (not group_received and
                        frame.step - packet['step'] < 2 * max(0, count - 1)):
                    return np.asarray(self.brain.ekf.x[:2], dtype=float)
            if own_bombs_done or comm.all_acknowledged():
                return None
            if comm.disabled:
                # Radio silence cannot distribute any plan. Exit via a measured
                # radio-on location if a contact mission is worthwhile.
                exit_goal = self._comm_exit_waypoint(frame)
                if exit_goal is None:
                    return None
                return (exit_goal if self._relay_has_value(exit_goal, frame)
                        else None)
            goal = self._meeting_point()
            return goal if self._relay_has_value(goal, frame) else None

        if not comm.outage_seen:
            return None
        window, forced = self._plan_steps()
        # Once the scheduled assembly begins, all drones without a mission
        # converge on the *same* observed hub (or their locally reachable
        # centre). Past No-Com samples must not divert each drone to a
        # different nearest-safe point. Actual radio-off always exits first.
        if frame.step >= forced:
            if comm.disabled:
                return self._comm_exit_waypoint(frame)
            goal = self._meeting_point()
            if self.brain.rejected.get(self.brain.grid.index(goal), -1) > frame.step:
                return None
            return goal
        remaining = self.brain.remaining_steps()
        if (self._id == 0 and frame.step < forced - 150 and remaining > 500):
            return None  # leader continues mapping until a plan can be built
        early_sync = (not own_bombs_done
                      and frame.step < max(window, forced - 180) and remaining > 580)
        if early_sync:
            if self._id == 0 or frame.step < max(50, window - 200) + 35 * self._id:
                return None
            if (self._comm_sync_started < 0 and
                    (frame.step < self._comm_sync_retry_at or
                     frame.step - self._comm_last_leader_contact < 180)):
                return None
            if self._comm_sync_started < 0:
                self._comm_sync_started = frame.step
            if (frame.step - self._comm_sync_started >= 160 or
                    (self._comm_sync_direct_since is not None and
                     frame.step - self._comm_sync_direct_since >= 20)):
                self._comm_sync_retry_at = frame.step + 230
                self._comm_sync_started = -1
                self._comm_sync_direct_since = None
                return None
        point = self.brain.ekf.x[:2]
        if comm.disabled:
            return self._comm_exit_waypoint(frame)
        recovery = comm.recovery_waypoint(point, frame.step)
        if recovery is not None:
            return np.asarray(recovery, dtype=float)
        for goal in comm.candidates(point):
            if self.brain.rejected.get(self.brain.grid.index(goal), -1) <= frame.step:
                return np.asarray(goal, dtype=float)
        return None

    def _rendezvous_goal(self, step):
        # Fixed peripheral parking slots prevent a finished drone from
        # continually circling the rendezvous area.
        if self._finish_ring_goal is None:
            radius = self.RENDEZVOUS_RING_RADIUS - 25.0
            if self._team_size > 1:
                # Leave a margin below the strict 150px radio limit.
                radius = min(radius, (RANGE_COMMUNICATION - 15.0) /
                             (2.0 * math.sin(math.pi / self._team_size)))
            phase = 2 * math.pi * self._id / max(1, self._team_size)
            ideal = np.array([radius * math.cos(phase),
                              radius * math.sin(phase)], dtype=float)
            self._finish_ring_goal = self._nearest_blue_free_goal(
                ideal, max_radius=self.RENDEZVOUS_RING_RADIUS - 20.0)
        return self._finish_ring_goal

    def _in_finish_circle(self):
        return bool(self.brain.ekf.initialized and
                    np.linalg.norm(self.brain.ekf.x[:2]) <= self.RENDEZVOUS_RING_RADIUS)

    def _finish_park_command(self):
        self.brain.stage = 'FINISH_WAIT'
        self.brain.path = []
        return dict(forward=0.0, lateral=0.0, rotation=0.0, grasper=0)

    def _at_finish_parking(self, frame):
        comm = self._communication
        if comm.disabled:
            return False
        if comm.outage_seen:
            packet = self._global_bomb_plan
            shared = (comm._point(packet.get('finish_rendezvous'))
                      if isinstance(packet, dict) else None)
            point = (shared if shared is not None else
                     comm.hub[1] if comm.hub is not None else comm.home)
            if point is not None:
                return np.linalg.norm(self.brain.ekf.x[:2] - np.asarray(point)) <= 35
            return False
        return np.linalg.norm(self.brain.ekf.x[:2] - self._rendezvous_goal(frame.step)) <= 20

    def _finish_motion_command(self, frame):
        """After the last bomb, converge on a shared radio-confirmed leader hub.

        A temporary radio outage while crossing the zone must *not* replace
        that common destination with the nearest entry-side safe sample. That
        old switch caused the observed Map09 drone-3 boundary ping-pong.
        """
        comm = self._communication
        if comm.outage_seen:
            # All peers that received leader gossip can independently select
            # the same destination, including while their own radio is off.
            packet = self._global_bomb_plan
            shared = (comm._point(packet.get("finish_rendezvous"))
                      if isinstance(packet, dict) else None)
            point = (shared if shared is not None else
                     comm.hub[1] if comm.hub is not None else comm.home)
            if point is not None:
                point = np.asarray(point, dtype=float)
                if not comm.disabled and np.linalg.norm(self.brain.ekf.x[:2] - point) <= 35:
                    return self._finish_park_command()
                return self._command_to_goal(point, stage="COMM_FINISH")
            # Before any leader anchor is learned, use the actually observed
            # radio exits. This is an information limit, not a second rendezvous.
            if comm.disabled:
                point = self._comm_exit_waypoint(frame)
                if point is not None:
                    return self._command_to_goal(point, stage="COMM_EXIT")
            else:
                point = comm.recovery_waypoint(self.brain.ekf.x[:2], frame.step)
                if point is None:
                    point = comm.rendezvous(self.brain.ekf.x[:2])
                if point is not None:
                    return self._command_to_goal(point, stage="COMM_FINISH")
        goal = self._rendezvous_goal(frame.step)
        if not comm.disabled and np.linalg.norm(self.brain.ekf.x[:2] - goal) <= 20:
            return self._finish_park_command()
        return self._command_to_goal(goal, stage='CENTER_RING')

    def _update_finish_consensus(self, frame, peer_states):
        """Relay fleet completion without bypassing submission priority windows."""
        if self._fleet_finish.submit_ready:
            return
        if self._fleet_finish.done_mask != self._fleet_finish.full_mask:
            return
        self._fleet_finish.submit_ready = True

    # ------------------------------------------------------------------
    # Red-only submission duty / score-oriented post-processing
    # ------------------------------------------------------------------

    def _observe_disposal_bbox(self, frame):
        points = []
        if self.brain.ekf.initialized:
            p = self.brain.ekf.x[:2]
            heading = float(self.brain.ekf.x[2])
            for item in frame.semantic:
                if item.entity_type != "DISPOSAL_CENTER":
                    continue
                angle = heading + item.angle
                points.append((p[0] + item.distance * math.cos(angle),
                               p[1] + item.distance * math.sin(angle)))
        if points:
            xs, ys = zip(*points)
            box = [min(xs), min(ys), max(xs), max(ys)]
            if self._disposal_bbox is None:
                self._disposal_bbox = box
            else:
                self._disposal_bbox = [
                    min(self._disposal_bbox[0], box[0]),
                    min(self._disposal_bbox[1], box[1]),
                    max(self._disposal_bbox[2], box[2]),
                    max(self._disposal_bbox[3], box[3]),
                ]
        for state in self._peer_red_states():
            box = state.get("disposal_bbox")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    box = list(map(float, box))
                except (TypeError, ValueError):
                    continue
                if not all(map(math.isfinite, box)):
                    continue
                if self._disposal_bbox is None:
                    self._disposal_bbox = box
                else:
                    self._disposal_bbox = [min(self._disposal_bbox[0], box[0]),
                                           min(self._disposal_bbox[1], box[1]),
                                           max(self._disposal_bbox[2], box[2]),
                                           max(self._disposal_bbox[3], box[3])]

        # Propagate one shared bbox to navigation, trajectory union, and coverage.
        self.brain.grid.set_disposal_bbox(self._disposal_bbox)

    def _submission_grid(self):
        # The hub is not a wall.  Remove exactly the evidence the mapper proved
        # non-wall (semantic surface hits plus their filled extent); no geometric
        # margin, because expanding the observed rectangle erases real wall on
        # maps where the red zone touches one.
        support = self.brain.red_map.mapper.suppress_disposal_support(
            self._red_submission_support())[0]
        raw = (support >= self.brain.red_map.support_threshold).astype(np.uint8)
        try:
            refined, stats = refine_long_linear_wall_bands(
                raw, support, return_stats=True
            )
        except Exception as exc:  # optional score optimization must fail open
            refined, stats = raw, {"fallback": True, "error_type": type(exc).__name__}
        before_shrink = int(np.count_nonzero(refined))
        refined = shrink_submission_walls(refined)
        stats["submission_wall_width_px"] = 7
        stats["submission_shrink_removed_pixels"] = (
            before_shrink - int(np.count_nonzero(refined))
        )
        final = add_closed_playground_boundary(
            refined, CLOSED_PLAYGROUND_BORDER_THICKNESS
        )
        return final, stats

    # ------------------------------------------------------------------
    # Required public controller API
    # ------------------------------------------------------------------

    def define_message_for_all(self):
        if self._outgoing is None:
            return None
        # Return a value snapshot; no mutable controller/map objects are shared.
        result = dict(self._outgoing)
        if "submit_candidates" in result:
            result["submit_candidates"] = tuple(result["submit_candidates"])
        if isinstance(result.get("bomb_plan"), dict):
            result["bomb_plan"] = dict(result["bomb_plan"])
        return result

    def control(self):
        started = time.perf_counter()
        frame = capture_frame(self)
        peer_states = self._peer_red_states()
        self._placement_ledger.observe_local(self._mission.success_positions)
        new_placements = self._placement_ledger.receive(peer_states)
        observation = self._blue_observation(frame)
        observation.placed_bombs = self._placement_ledger.positions()
        self.brain.observe(observation)
        self._deployment_escape.observe(frame)
        self._observe_disposal_bbox(frame)
        if self.brain.ekf.initialized:
            self._communication.observe(
                self.brain.ekf.x[:2], self.communicator_is_disabled(), frame.step
            )
        self._communication.receive(peer_states)
        local_status = dict(
            identifier=self._id, step=int(frame.step),
            p=(tuple(map(float, self.brain.ekf.x[:2]))
               if self.brain.ekf.initialized else frame.gps),
            inventory=(int(frame.inventory) if type(frame.inventory) is int else None),
            placements=tuple(self._mission.success_positions))
        self._group_mission.observe(peer_states, frame.step,
                                   disabled=self._communication.disabled,
                                   local_status=local_status)
        crossing = self.brain.crossing
        if (self._id == 0 and self._team_size >= 8
                and self._global_bomb_plan is None and crossing is not None
                and self._fleet_snapshot.active_request(frame.step) is None
                and (frame.step >= crossing.assembly_step or
                     (self._plan_schedule.clock.ready and self._wall_limit is not None
                      and frame.walltime >= .42 * self._wall_limit))):
            self._fleet_snapshot.start(frame.step)
        self._fleet_snapshot.observe(peer_states, frame.step, local_status,
                                     disabled=self._communication.disabled)
        # Remote member inventories and placements propagate through the same
        # verified radio edges, rather than being silently replaced by the
        # standard two-bomb guess whenever a 4-drone component is multihop.
        planning_peers = (list(peer_states) +
                          self._group_mission.peer_states(peer_states) +
                          self._fleet_snapshot.peer_states(frame.step))
        new_placements += self._placement_ledger.receive(planning_peers)
        new_sightings = self._observe_visible_bombs(frame)
        if self.brain.ekf.initialized:
            self._handle_new_placements(frame, planning_peers, new_placements,
                                        new_sightings)
        if self._id != 0 and any(
                type(state.get('identifier')) is int and state['identifier'] == 0
                and type(state.get('step')) is int
                and 0 <= frame.step - state['step'] <= 2
                for state in peer_states):
            self._comm_last_leader_contact = frame.step
            if self._comm_sync_started >= 0 and self._comm_sync_direct_since is None:
                self._comm_sync_direct_since = frame.step
        # A past radio outage is not an active crossing obstruction.  The
        # dedicated contact goal below preempts crossing only when needed.
        self.brain.comm_override = self._communication.disabled
        if self.brain.comm_override and self.brain._crossing_target is not None:
            self.brain.cancel_crossing()
            self.brain.last_decision = -1000

        # Fleet completion gossip uses only legal teammate messages.  It never
        # reads the evaluator's explored_map or any global state.
        self._fleet_finish.receive(peer_states, frame.step)
        own_inventory = frame.inventory if isinstance(frame.inventory, int) else None
        own_bombs_done = (own_inventory == 0 and self._mission.pending is None)
        self._fleet_finish.set_local_done(own_bombs_done)

        target = None
        finish_explore_active = False
        finish_explore_age = None
        if not self.brain.ekf.initialized:
            command = dict(forward=0.0, lateral=0.0, rotation=.18, grasper=0)
        else:
            # A bomb-complete drone leaves exploration and converges on the
            # shared finish rendezvous. A bounded deployment escape,
            # if active, finishes first because it is part of the place action.
            # The plan leader keeps evaluating re-plans for the rest of the
            # fleet even after its own inventory is empty.
            self.brain._finish_explore_mode = False
            self._maybe_build_global_plan(frame, planning_peers)
            self._communication.set_plan(self._global_bomb_plan)
            command = self._deployment_escape.command(frame)
            if command is None:
                if own_bombs_done:
                    # A finished carrier can use one bounded window for missing
                    # observations while teammates still place their bombs.
                    probe = getattr(self, '_finish_explore_started', None)
                    if probe is None:
                        self._finish_explore_started = probe = frame.step
                    wall_left = (0. if self._wall_limit is None else
                                 self._wall_limit - frame.walltime)
                    fill_gaps = (self._distributed_deployment
                                 and frame.step - probe < 150 and wall_left >= 45
                                 and not self._fleet_finish.submit_ready
                                 and self._fleet_finish.done_mask != self._fleet_finish.full_mask)
                    finish_explore = (fill_gaps and
                                      not self._at_finish_parking(frame))
                    self.brain._finish_explore_mode = finish_explore
                    if finish_explore:
                        finish_explore_active = True
                        finish_explore_age = frame.step - probe
                        if self.brain.stage != 'EXPLORE':
                            self.brain.choose()
                        command = self.brain.decide()
                    else:
                        command = self._finish_motion_command(frame)
                else:
                    contact_goal = (None if self._distributed_deployment else
                                    self._communication_goal(frame, own_bombs_done))
                    target = (None if contact_goal is not None else
                              self._update_global_bomb_target(frame, planning_peers))
                    if self._global_bomb_plan is not None:
                        contact_mode = 'relay' if contact_goal is not None else 'place'
                        if contact_mode != self._last_contact_mode:
                            self._last_contact_mode = contact_mode
                            print('[red-handoff] ' + json.dumps({
                                'step': int(frame.step), 'identifier': self._id,
                                'decision': contact_mode,
                                'ack_mask': self._communication.ack_mask,
                                'goal': (None if contact_goal is None else
                                         [round(float(v), 1) for v in contact_goal]),
                                'remaining': round(float(self.brain.remaining_steps()), 1),
                            }, ensure_ascii=True))
                    if contact_goal is not None:
                        command = self._contact_command(contact_goal)
                    elif target is not None:
                        self._comm_transit_goal = None
                        self.brain.cancel_crossing()
                        command = self._command_to_goal(target["position"])
                    elif (self.brain.crossing is not None and self._id != 0
                          and frame.step >= self.brain.crossing.assembly_step
                          and self._mission.pending is None):
                        rendezvous = self.brain._crossing_goal()
                        if rendezvous is None:
                            command = self.brain.decide()
                        elif (np.linalg.norm(self.brain.ekf.x[:2] - rendezvous)
                              <= self.brain.CROSSING_ARRIVAL):
                            # Stay within radio range until a valid bomb task arrives.
                            self.brain.stage = "CROSSING"
                            command = self.brain.track(self.brain.ekf.x[:2], False, 0)
                            command["rotation"] = .18
                        else:
                            command = self._command_to_goal(rendezvous, stage="CROSSING")
                    elif (self._id == 0 and self._global_bomb_plan is None
                          and self.brain.crossing is not None
                          and self._mission.pending is None
                          and (meeting := self._leader_preplan_meeting(frame)) is not None):
                        if self._last_contact_mode != 'leader_assembly':
                            self._last_contact_mode = 'leader_assembly'
                            print('[red-handoff] ' + json.dumps({
                                'step': int(frame.step), 'identifier': self._id,
                                'decision': 'leader_assembly',
                                'goal': [round(float(v), 1) for v in meeting],
                                'forced_step': self.brain.crossing.forced_step,
                            }, ensure_ascii=True))
                        if np.linalg.norm(self.brain.ekf.x[:2] - meeting) <= self.brain.CROSSING_ARRIVAL:
                            self.brain.stage = 'CROSSING'
                            command = self.brain.track(self.brain.ekf.x[:2], False, 0)
                            command['rotation'] = .18
                        else:
                            command = self._command_to_goal(meeting, stage='CROSSING')
                    else:
                        self._comm_transit_goal = None
                        if self.brain.stage in ('COMM_HANDOFF', 'COMM_EXIT'):
                            self.brain.stage = 'EXPLORE'
                            self.brain.goal = None
                            self.brain.path = []
                            self.brain.last_decision = -1000
                        command = self.brain.decide()
                    if target is not None and self.brain.path:
                        site = np.asarray(target["position"], dtype=float)
                        endpoint = np.asarray(self.brain.path[-1], dtype=float)
                        if (np.linalg.norm(endpoint - site) > self.GLOBAL_PLACE_TOLERANCE
                                and getattr(self.brain, "_red_route_status", "unreachable") != "limit"):
                            self._retire_bomb_target(target)
                            self._replacement = self._replacement_site(
                                frame, planning_peers, self._fleet_placements(planning_peers),
                                from_point=tuple(site), prefer_near=True,
                            )
                            target = None

        self._election.receive(peer_states, frame.step)
        # Fine-map coverage decodes red tiles, so publish at a bounded cadence.
        # All election fields describe the *red* map, not blue navigation.
        in_finish_circle = bool(own_bombs_done and self._in_finish_circle())
        previous_record = self._election._records.get(self._id)
        if (frame.step % 16 == self._id % 16 or previous_record is None
                or bool(previous_record[8]) != in_finish_circle):
            red_map = self.brain.red_map
            statuses = red_map.fusion.source_status(frame.step)
            self._election_coverage = self._red_fused_coverage()
            self._election.observe_local(
                frame.step, self._election_coverage, statuses,
                sum(item["received_tiles"] for item in statuses),
                int(red_map.mapper.pending_tiles),
                float(np.mean(red_map.mapper.observed)),
                in_circle=in_finish_circle,
            )
        coverage = self._election_coverage

        inventory = own_inventory if own_inventory is not None else 0
        placement_allowed = False
        placement_score = 0.0
        if target is not None and self.brain.ekf.initialized:
            distance_to_site = np.linalg.norm(
                self.brain.ekf.x[:2] - np.asarray(target["position"], dtype=float)
            )
            if distance_to_site <= self.GLOBAL_PLACE_TOLERANCE:
                placement_allowed = True
                placement_score = max(24.0, float(target["gain"]))

        self._update_finish_consensus(frame, peer_states)

        remaining_wall = None if self._wall_limit is None else self._wall_limit - frame.walltime
        # One last stationary placement attempt before the emergency
        # map-submission deadline. This does not change normal target legality.
        last_chance_place = (remaining_wall is not None and
                             self.EMERGENCY_SUBMISSION_SECONDS < remaining_wall <= 8)
        emergency = frame.step >= self._mission.hard_step - 2 or (
            remaining_wall is not None
            and remaining_wall <= self.EMERGENCY_SUBMISSION_SECONDS
        )
        finish_ready = bool(self._fleet_finish.submit_ready)
        circle_priority_due = (remaining_wall is not None and
                               remaining_wall <= self.EMERGENCY_SUBMISSION_SECONDS +
                                                 self.CIRCLE_SUBMISSION_LEAD_SECONDS)
        outside_priority_due = (remaining_wall is not None and
                                remaining_wall <= self.EMERGENCY_SUBMISSION_SECONDS +
                                                  self.OUTSIDE_SUBMISSION_LEAD_SECONDS)
        submit_winner, submission_authorized, submission_reason = (
            self._election.submission_choice(
                frame.step, peer_states, own_bombs_done,
                emergency_due=emergency,
                circle_priority_due=circle_priority_due,
                outside_priority_due=outside_priority_due,
                finish_ready=finish_ready,
            )
        )
        # The provisional winner has always guided map-tile transfer during
        # exploration.  Keep that recipient until a submitter is authorized;
        # otherwise this submission-only change would also alter map fusion.
        map_recipient = (submit_winner if submission_authorized else
                         self._election.winner(
                             frame.step, require_all=finish_ready and not emergency))
        decision = self._mission.update(
            frame, command, peer_states=planning_peers,
            walltime_remaining=remaining_wall,
            placement_allowed=placement_allowed,
            placement_score=placement_score,
            emergency_place=last_chance_place,
            quiescence_step=(frame.step if finish_ready else None),
            submission_allowed=(submission_authorized and submit_winner == self._id),
            estimated_position=(tuple(map(float, self.brain.ekf.x[:2]))
                                if self.brain.ekf.initialized else None),
            placement_site=((self._global_bomb_plan.get("digest"), target["site"])
                            if target is not None and self._global_bomb_plan is not None
                            and target["site"] >= 0 else None),
            confirmed_positions=self._fleet_placements(planning_peers),
        )
        self._placement_ledger.observe_local(self._mission.success_positions)

        if decision.status.get('attempt_failed') and self._attempted_bomb_target is not None:
            failed_target = self._attempted_bomb_target
            self._attempted_bomb_target = None
            self._deployment_escape._active = False
            self._retire_bomb_target(failed_target)
            self._replacement = self._replacement_site(
                frame, planning_peers, self._fleet_placements(planning_peers),
                from_point=tuple(map(float, self.brain.ekf.x[:2])),
                prefer_near=True, excluded=(failed_target['position'],),
            )
            print('[red-placement-retarget] ' + json.dumps({
                'step': int(frame.step), 'identifier': self._id,
                'reason': 'rejected_place_command',
                'old_site': int(failed_target['site']),
                'replacement': None if self._replacement is None
                               else int(self._replacement[0]),
            }), flush=True)
        elif decision.status.get('attempt_confirmed'):
            progress = getattr(self, '_task_progress', None)
            attempted = self._attempted_bomb_target
            if (progress is not None and attempted is not None and
                    progress.key == (attempted['site'], *attempted['position'])):
                started_wall = getattr(progress, 'started_walltime', None)
                print('[red-navigation-complete] ' + json.dumps(dict(
                    identifier=self._id, step=frame.step, site=attempted['site'],
                    position=attempted['position'], gain=attempted['gain'],
                    task_steps=frame.step-progress.started,
                    task_wall_seconds=(None if started_wall is None else
                                       frame.walltime-started_wall),
                    recoveries=progress.recoveries,
                    backend=os.environ.get('SWARM_RED_STABLE_PLANNER', 'dstar'))), flush=True)
            self._attempted_bomb_target = None

        if decision.status.get('placement_conflict') and target is not None:
            self._retire_bomb_target(target)
            self._replacement = self._replacement_site(
                frame, planning_peers, self._fleet_placements(planning_peers),
                from_point=tuple(map(float, self.brain.ekf.x[:2])),
                prefer_near=True, excluded=(target['position'],),
            )
            print('[red-placement-conflict] ' + json.dumps({
                'step': int(frame.step), 'identifier': self._id,
                'old_site': int(target['site']),
                'replacement': None if self._replacement is None
                               else int(self._replacement[0]),
            }), flush=True)
        if decision.command.get("place_bomb"):
            if decision.status["emergency_place_attempt"]:
                print("[red-emergency-place] " + json.dumps({
                    "identifier": self._id, "step": frame.step,
                    "wall_remaining": round(float(remaining_wall), 2),
                    "inventory": own_inventory,
                }, ensure_ascii=True))
            else:
                self._attempted_bomb_target = None if target is None else dict(target)
                self._deployment_escape.prepare_deployment_escape(frame)
            self._global_bomb_task = None
            self._replacement = None
        elif decision.status.get("result") in ("confirmed", "failed"):
            if target is None:
                self._global_bomb_task = None

        # Build one combined packet: blue generic cooperation + red task state.
        outgoing = self.brain.red_message(
            peer_states=peer_states, preferred_peer=map_recipient
        ) or {
            "schema": 1, "id": self._id, "t": frame.step,
            "p": list(frame.gps) if frame.gps is not None else [0.0, 0.0],
            "v": [0.0, 0.0], "stage": "RELOCALIZE", "tiles": [],
        }
        outgoing.update(decision.status)
        # Fresh direct-peer count is only used for the outside-circle tier.
        direct_submit_peers = {state['identifier'] for state in peer_states
            if type(state.get('identifier')) is int
            and 0 <= state['identifier'] < self._team_size
            and state['identifier'] != self._id
            and type(state.get('step')) is int
            and frame.step - 2 <= state['step'] <= frame.step}
        outgoing.update(
            submit_in_circle=in_finish_circle,
            submit_direct_peers=len(direct_submit_peers),
            placement_events=self._placement_ledger.packet(),
            protocol="red-blue-v1",
            map_coverage=coverage,
            submit_candidates=self._election.snapshot(frame.step),
            submit_winner=map_recipient,
            finish_sync=self._fleet_finish.packet(frame.step),
            comm_sync=self._communication.packet(),
            finish_stage=(
                "submit_ready" if finish_ready else
                "center_ring" if own_bombs_done else "mission"
            ),
            disposal_bbox=(None if self._disposal_bbox is None else tuple(self._disposal_bbox)),
            group_links=self._group_mission.packet(),
            group_states=self._group_mission.status_packet(),
            fleet_snapshot=self._fleet_snapshot.packet(frame.step),
            bomb_plans=self._plan_book.advertise(),
            bomb_plan=self._global_bomb_plan,
            bomb_mission=(None if target is None else {
                "site": target["site"],
                "position": target["position"],
                "gain": target["gain"],
                "primary": target["primary"],
            }),
            blue_stack={
                "localization": "PoseEKF",
                "mapping": "Blue BeliefGrid nav + Red OccupancyMapper submission",
                "planning": "A*+frontier on Blue BeliefGrid",
                "motion": "track+shield + bounded deployment escape",
                "fusion": "blue peer-map-deltas + independent red wall tiles",
                "finishing": "observed safe radio hub + relayed completion mask",
            },
        )
        self._outgoing = outgoing

        if self._visual_enabled and self.brain.ekf.initialized:
            point = tuple(map(float, self.brain.ekf.x[:2]))
            last = self._visual_history[-1] if self._visual_history else None
            if last is None or math.dist(last[1], point) >= 6:
                self._visual_history.append((frame.step, point))

        if decision.submit and not self._submitted:
            grid, refinement = self._submission_grid()
            self.submit_exploration_map(grid)
            self._submitted = True
            durations = np.asarray(list(self._control_durations) + [time.perf_counter() - started]) * 1000
            peer_ids = sorted({state.get("identifier") for state in peer_states
                               if type(state.get("identifier")) is int})
            print("[red-v1] " + json.dumps({
                "event": "submit",
                "identifier": self._id,
                "step": frame.step,
                "inventory": frame.inventory,
                "red_fused_coverage": round(coverage, 6),
                "wall_pixels": int(grid.sum()),
                "map_sources": sorted(set(peer_ids) | {self._id}),
                "peer_state_ids": peer_ids,
                "direct_peer_ids": sorted({state.get("identifier") for state in peer_states
                    if type(state.get("identifier")) is int
                    and type(state.get("step")) is int and frame.step - 2 <= state["step"] <= frame.step}),
                "boundary_prior_px": CLOSED_PLAYGROUND_BORDER_THICKNESS,
                "crossings": {
                    "schedule": (None if self.brain.crossing is None else
                                 [self.brain.crossing.start_step,
                                  self.brain.crossing.forced_step]),
                    "count": len(self.brain.crossing_events),
                    "events": list(self.brain.crossing_events)[-8:],
                },
                "submission_election": self._election.diagnostics(frame.step),
                "submission_reason": submission_reason,
                "fleet_finishing": self._fleet_finish.diagnostics(),
                "communication": {
                    **self._communication.stats,
                    "outage_seen": self._communication.outage_seen,
                    "disabled_envelope": self._communication.blocked_envelope,
                    "hub": self._communication.hub,
                    "home": self._communication.home,
                    "ack_mask": self._communication.ack_mask,
                },
                "linear_refinement": refinement,
                "disposal_bbox": self._disposal_bbox,
                "blue_planning_stats": dict(self.brain.grid.planning_stats),
                "red_mapping": self.brain.red_map.diagnostics(),
                "blue_shield_count": int(self.brain.shield_count),
                "thickwall": {
                    "frontier_probes": self.brain._thickwall_probe_count,
                    "candidates": self._global_bomb_planner.stats.get("thickwall_candidates", []),
                },
                "global_bomb_planner": {
                    **dict(self._global_bomb_planner.stats),
                    "commit_schedule": self._global_plan_snapshot_info,
                    "plan_digest": (None if self._global_bomb_plan is None
                                    else self._global_bomb_plan.get("digest")),
                    "primary_count": (0 if self._global_bomb_plan is None
                                      else int(self._global_bomb_plan.get("primary_count", 0))),
                    "failed_sites": tuple(sorted(self._global_bomb_failed)),
                },
                "control_p50_ms": round(float(np.quantile(durations, .5)), 3),
                "control_p95_ms": round(float(np.quantile(durations, .95)), 3),
                "control_max_ms": round(float(durations.max()), 3),
                "termination_status": decision.status,
            }, ensure_ascii=True))

        control_duration = time.perf_counter() - started
        if (finish_explore_active and finish_explore_age % 15 == 0):
            goal = self.brain.goal
            print('[red-finish-explore-diagnostic] ' + json.dumps({
                'identifier': self._id,
                'step': int(frame.step),
                'age': int(finish_explore_age),
                'control_ms': round(control_duration * 1000, 3),
                'stage': self.brain.stage,
                'reason': getattr(self.brain, '_exploration_choice_reason', None),
                'no_target': goal is None,
                'goal': (None if goal is None else
                         [round(float(value), 1) for value in goal]),
                'path_points': len(self.brain.path),
                'last_plan': int(self.brain.last_plan),
                'position': [round(float(value), 1)
                             for value in self.brain.ekf.x[:2]],
                'command': {
                    key: round(float(command.get(key, 0.)), 3)
                    for key in ('forward', 'lateral', 'rotation')
                },
            }, ensure_ascii=True), flush=True)
        self._control_durations.append(control_duration)
        return decision.command

    # ------------------------------------------------------------------
    # Blue GUI trajectory/path visualization migrated to red
    # ------------------------------------------------------------------

    def draw_top_layer(self):
        if not self._visual_enabled:
            self.draw_identifier()
            return
        if not self.brain.ekf.initialized:
            return
        import arcade

        palette = ((34, 113, 219), (231, 116, 35), (27, 155, 111), (180, 68, 175),
                   (210, 54, 71), (74, 157, 175), (151, 123, 31), (111, 89, 206),
                   (84, 127, 52), (211, 87, 135), (58, 85, 142), (163, 95, 53))
        color = palette[self._id % len(palette)]
        center, zoom, offset = self._visual_transform

        def screen(point):
            return ((float(point[0]) - center[0]) * zoom + offset[0],
                    (float(point[1]) - center[1]) * zoom + offset[1])

        if self._visual_trails:
            faded = tuple((channel + 3 * 255) // 4 for channel in color)
            segment = []
            previous = None
            for tick, point in self._visual_history:
                if previous is not None and (tick - previous[0] > 60
                                             or math.dist(point, previous[1]) > 90):
                    if len(segment) > 1:
                        arcade.draw_line_strip(segment, faded, 1)
                    segment = []
                segment.append(screen(point))
                previous = (tick, point)
            if len(segment) > 1:
                arcade.draw_line_strip(segment, faded, 1)

        if self._visual_paths and self.brain.path:
            points = [screen(self.brain.ekf.x[:2]),
                      *(screen(point) for point in self.brain.path)]
            arcade.draw_line_strip(points, color, 2)
        if self._visual_paths and self.brain.goal is not None:
            x, y = screen(self.brain.goal)
            arcade.draw_circle_outline(x, y, 5, color, 2)

        x, y = screen(self.brain.ekf.x[:2])
        arcade.draw_circle_outline(x, y, 19 * zoom, color, 1)
        phase = str(self.brain.stage).replace("RED_", "").upper()
        label = f"{self._id} {phase}"
        if self._visual_label is None:
            self._visual_label = arcade.Text(label, x + 13, y + 13, color, 9, bold=True)
        if self._visual_label.text != label:
            self._visual_label.text = label
        self._visual_label.x, self._visual_label.y = x + 13, y + 13
        self._visual_label.draw()
