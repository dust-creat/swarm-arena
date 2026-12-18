# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Adapter: red OccupancyMapper under the blue planner/controller interface.

Only the mapping layer is replaced.  Blue PoseEKF, frontier/A*, motion tracking,
collision shield and task logic continue to consume the same BeliefGrid API.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR

from . import blue_reference_core as blue
from .fusion import MapFusion
from .mapping import OccupancyMapper
from .sensing import SensorFrame, SemanticObservation
from .settings import MappingSettings


@dataclass(frozen=True)
class _PoseView:
    position: tuple[float, float]
    heading: float
    position_std: float
    heading_std: float

    @property
    def valid(self):
        return (np.all(np.isfinite(self.position)) and math.isfinite(self.heading)
                and math.isfinite(self.position_std) and math.isfinite(self.heading_std))


class RedMappingGrid(blue.BeliefGrid):
    """Red map evidence with the unchanged blue planning/grid API."""

    def __init__(self, size, identifier, team_size):
        settings = MappingSettings()  # original red 8 px / 3-step mapper settings
        super().__init__(size, cell=settings.resolution)
        self.identifier = int(identifier)
        self.mapper = OccupancyMapper(
            size, settings=settings, update_phase=self.identifier
        )
        self.fusion = MapFusion(
            self.identifier, int(team_size), size,
            tile_size=self.mapper.tile_size, resolution=settings.resolution,
        )
        # Blue-facing self.logodds stays separate from mapper.log_odds because
        # peer navigation fusion must not be republished as local red evidence.
        self._last_t = -1

    @staticmethod
    def _frame(o):
        semantic = tuple(
            SemanticObservation(d.kind, float(d.distance), float(d.angle), bool(d.grasped))
            for d in (o.detections or ())
            if blue.finite((d.distance, d.angle), 2)
        )
        lidar = None if o.lidar is None else np.asarray(o.lidar, dtype=float)
        angles = np.asarray(o.angles, dtype=float) if o.angles is not None else np.empty(0)
        return SensorFrame(
            step=int(o.t), walltime=float(o.walltime),
            gps=None, compass=None, odometry=None,
            lidar=lidar, ray_angles=angles, semantic=semantic,
            inventory=None, health=int(o.health) if math.isfinite(float(o.health)) else None,
        )

    @staticmethod
    def _pose(ekf_pose, covariance):
        covariance = np.asarray(covariance, dtype=float)
        xy = covariance[:2, :2]
        try:
            pstd = math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(xy)))))
        except np.linalg.LinAlgError:
            pstd = math.inf
        hstd = math.sqrt(max(0.0, float(covariance[2, 2])))
        return _PoseView(
            (float(ekf_pose[0]), float(ekf_pose[1])), float(ekf_pose[2]),
            pstd, hstd,
        )

    def update_from_ekf(self, o, ekf_pose, covariance):
        """Run the original red mapper, then expose its coarse map to blue A*."""
        self._last_t = int(o.t)
        before = self.mapper.log_odds.copy()
        observed_before = self.mapper.observed.copy()
        updated = self.mapper.update(self._frame(o), self._pose(ekf_pose, covariance))
        if not updated:
            return False

        changed = (self.mapper.log_odds != before) | (self.mapper.observed != observed_before)
        # Red coarse rows are image/world +Y first.  Blue grid rows are world
        # -Y first, so expose a vertically flipped view to the blue planner.
        changed_blue = changed[::-1]
        local_blue = self.mapper.log_odds[::-1]
        observed_blue = self.mapper.observed[::-1]
        self.logodds[changed_blue] = local_blue[changed_blue]
        self.seen[observed_blue & (self.seen == 0)] = max(1, int(o.t))
        self.seen[changed_blue] = max(1, int(o.t))

        ys, xs = np.nonzero(changed_blue)
        self.dirty.update(zip(ys.tolist(), xs.tolist()))
        self._update_blue_coverage(o, ekf_pose)
        return True

    def update(self, o, pose):
        # Controller.observe is overridden to provide the EKF covariance.
        raise RuntimeError("RedMappingGrid.update_from_ekf must be used")

    def _update_blue_coverage(self, o, pose):
        """Preserve blue exploration-coverage bookkeeping; do not alter occupancy."""
        if not blue.finite(o.lidar) or not blue.finite(o.angles):
            return
        if len(o.lidar) != len(o.angles):
            return
        p, theta = np.asarray(pose[:2], float), float(pose[2])
        bomb_beams = getattr(o, "red_bomb_beams", None)
        if bomb_beams is None or np.size(bomb_beams) != len(o.lidar):
            bomb_beams = np.zeros(len(o.lidar), dtype=bool)
        for k in range(0, len(o.lidar), 3):
            if bomb_beams[k]:
                continue
            distance, angle = float(o.lidar[k]), float(o.angles[k])
            if not math.isfinite(distance) or distance <= 0:
                continue
            distance = min(distance, float(MAX_RANGE_LIDAR_SENSOR))
            direction = np.array([math.cos(theta + angle), math.sin(theta + angle)])
            cells = self.ray_cells(p, p + distance * direction)
            if len(cells) <= 1:
                continue
            free = np.asarray(cells[:-1], int)
            ys, xs = free[:, 0], free[:, 1]
            px = (xs + .5) * self.cell - self.size[0] / 2
            py = (ys + .5) * self.cell - self.size[1] / 2
            inside = (px - p[0]) ** 2 + (py - p[1]) ** 2 < 95 ** 2
            cy, cx = ys[inside], xs[inside]
            self.coverage[cy, cx] = np.minimum(1.0, self.coverage[cy, cx] + .15)
            self.bomb_probability[cy, cx] *= .99

    def _publish_red_tiles(self, t):
        if int(t) % 8 != self.identifier % 8:
            return
        for snapshot in self.mapper.drain_tile_snapshots(32 if self.fusion._epoch else 8):
            self.fusion.publish_local(*snapshot)

    def deltas(self, t, maximum=100):
        """Keep blue coarse peer deltas and add red fine-wall map tiles."""
        self._publish_red_tiles(t)
        self.fusion.advertise_local_state(
            int(t), pending_tiles=self.mapper.pending_tiles, terminal=False
        )
        return {
            "nav": super().deltas(t, maximum=maximum),
            "wall": self.fusion.make_payload(int(t)),
        }

    def merge(self, payload):
        if not payload:
            return
        if not isinstance(payload, dict):
            return
        nav = payload.get("nav", ())
        if nav:
            super().merge(nav)
        wall = payload.get("wall")
        if isinstance(wall, dict):
            self.fusion.receive((wall,), max(0, self._last_t))

    def submission_support(self):
        """Fleet-fused red fine-resolution wall confidence, scorer orientation."""
        return self.fusion.submission_support(self.mapper)

    @property
    def red_support_threshold(self):
        return float(self.mapper.settings.support_threshold)

    def red_mapping_diagnostics(self):
        summary = self.fusion.summary()
        return {
            "resolution": int(self.mapper.settings.resolution),
            "scans_used": int(self.mapper.scans_used),
            "max_wall_support": float(self.mapper.wall_support.max()),
            "pending_tiles": int(self.mapper.pending_tiles),
            "fusion_sources": tuple(summary.get("sources", ())),
            "fusion_source_tiles": int(summary.get("source_tiles", 0)),
            "fusion_received_tiles": int(summary.get("received_tiles", 0)),
        }


class RedSubmissionMap:
    """Red high-resolution evidence used only for wall-value and submission.

    Navigation keeps the controller's original blue BeliefGrid.  This sidecar
    consumes the same blue PoseEKF estimate, maintains the original red
    OccupancyMapper/wall-tile fusion, and never feeds occupancy back into A*.
    """

    def __init__(self, size, identifier, team_size):
        settings = MappingSettings()
        self.identifier = int(identifier)
        self.mapper = OccupancyMapper(size, settings=settings, update_phase=self.identifier)
        self.fusion = MapFusion(
            self.identifier, int(team_size), size,
            tile_size=self.mapper.tile_size, resolution=settings.resolution,
        )
        self._last_t = -1

    def update_from_ekf(self, o, ekf_pose, covariance):
        self._last_t = int(o.t)
        return self.mapper.update(
            RedMappingGrid._frame(o), RedMappingGrid._pose(ekf_pose, covariance)
        )

    def _publish_local(self, t):
        if int(t) % 8 != self.identifier % 8:
            return
        for snapshot in self.mapper.drain_tile_snapshots(32 if self.fusion._epoch else 8):
            self.fusion.publish_local(*snapshot)

    @staticmethod
    def _fusion_peer_messages(peer_states):
        return tuple(
            {"identifier": state["identifier"], "fusion": state["red_wall"]}
            for state in peer_states if "red_wall" in state
        )

    def payload(self, t, peer_states=(), preferred_peer=None):
        self._publish_local(t)
        self.fusion.advertise_local_state(
            int(t), pending_tiles=self.mapper.pending_tiles, terminal=False
        )
        return self.fusion.make_payload(
            int(t),
            peer_messages=self._fusion_peer_messages(peer_states),
            preferred_peer=preferred_peer,
        )

    def merge(self, payload, t):
        if isinstance(payload, dict):
            self.fusion.receive((payload,), max(0, int(t)))

    def submission_support(self):
        return self.fusion.submission_support(self.mapper)

    @property
    def support_threshold(self):
        return float(self.mapper.settings.support_threshold)

    def diagnostics(self):
        summary = self.fusion.summary()
        return {
            "resolution": int(self.mapper.settings.resolution),
            "scans_used": int(self.mapper.scans_used),
            "max_wall_support": float(self.mapper.wall_support.max()),
            "pending_tiles": int(self.mapper.pending_tiles),
            "fusion_sources": tuple(summary.get("sources", ())),
            "fusion_source_tiles": int(summary.get("source_tiles", 0)),
            "fusion_received_tiles": int(summary.get("received_tiles", 0)),
        }
