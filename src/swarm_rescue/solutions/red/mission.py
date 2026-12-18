# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Per-drone placement acknowledgements and safe execution of an authorized submission."""
from dataclasses import dataclass
import math
from numbers import Integral


@dataclass(frozen=True)
class MissionDecision:
    command: dict
    submit: bool
    status: dict


class MissionManager:
    def __init__(self, identifier, max_steps, team_size=1, initial_delay=0):
        if max_steps < 8:
            raise ValueError("Need max_steps >= 8")
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self.hard_step = int(max_steps) - 1
        self.pending = None
        # Retain the original first-placement warm-up, without imposing a
        # minimum interval between later placement attempts.
        self.first_attempt_step = int(initial_delay) + self.identifier * 3
        self.last_result = "none"
        self.successes = 0
        self.failures = 0
        self.success_positions = []
        self.completed_sites = set()
        self.peers = {}
        self.quiet_since = None
        self.submitted = False
        self.emergency_attempted = False

    @staticmethod
    def _position(frame):
        try:
            x, y = float(frame.gps[0]), float(frame.gps[1])
            return (x, y) if math.isfinite(x) and math.isfinite(y) else None
        except (AttributeError, TypeError, IndexError, ValueError):
            return None

    @staticmethod
    def _point(value):
        if value is None:
            return None
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None

    def _receive(self, states, step):
        for state in states:
            try:
                identifier, sent = int(state["identifier"]), int(state["step"])
                if not 0 <= identifier < self.team_size or identifier == self.identifier:
                    continue
                if sent > step or sent < step - 12:
                    continue
                if identifier not in self.peers or sent > self.peers[identifier]["step"]:
                    self.peers[identifier] = dict(state)
            except (TypeError, ValueError, KeyError):
                continue

    def update(self, frame, command, peer_states=(), walltime_remaining=None,
               placement_allowed=True, quiescence_step=None, submission_allowed=False,
               placement_score=None,
               emergency_place=False,
               estimated_position=None, placement_site=None, confirmed_positions=()):
        """Call once per control frame; only an inventory drop confirms success.

        Unknown/stale peers do not imply empty inventory or death. At the
        deadline, waiting for messages is bounded to preserve a submission.
        """
        step = int(frame.step)
        raw_inventory = getattr(frame, "inventory", None)
        inventory = (int(raw_inventory) if isinstance(raw_inventory, Integral)
                     and not isinstance(raw_inventory, bool) and raw_inventory >= 0 else None)
        self._receive(peer_states, step)
        cmd = dict(command)
        cmd["place_bomb"] = 0
        resolved_now = False
        attempt_failed = False
        attempt_confirmed = False
        placement_conflict = False
        if self.pending is not None and step > self.pending["step"]:
            if inventory is not None or step >= self.pending["step"] + 2:
                success = inventory is not None and inventory < self.pending["inventory"]
                self.last_result = "confirmed" if success else "failed"
                attempt_failed = not success
                attempt_confirmed = success
                self.successes += int(success)
                self.failures += int(not success)
                if success:
                    if self.pending["position"] is not None:
                        self.success_positions = (self.success_positions + [self.pending["position"]])[-2:]
                    if self.pending.get("site") is not None:
                        self.completed_sites.add(self.pending["site"])
                self.pending = None
                resolved_now = True

        wall_quiet = walltime_remaining is not None and walltime_remaining <= 7
        quiet_step = self.hard_step - 3 if quiescence_step is None else int(quiescence_step)
        quiescent = step >= quiet_step or wall_quiet or self.submitted
        if not quiescent:
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = step
        quiet_frames = 0 if self.quiet_since is None else step - self.quiet_since

        placement_ranked = placement_score is None or placement_score >= 24.0
        force_place = (emergency_place and not self.emergency_attempted
                       and not self.submitted and self.pending is None and not resolved_now
                       and inventory is not None and inventory > 0)
        normal_place = (placement_allowed and placement_ranked and not quiescent
                        and not resolved_now and self.pending is None
                        and inventory is not None and inventory > 0
                        and step >= self.first_attempt_step)
        if force_place or normal_place:
            # Match the pose source used for navigation and global site planning.
            # GPS is unavailable precisely where repeated placement occurred.
            position = (self._point(estimated_position) if estimated_position is not None
                        else self._position(frame))
            known_positions = list(self.success_positions) + list(confirmed_positions)
            for state in self.peers.values():
                if step - state["step"] <= 12:
                    for point in state.get("placements", ()):
                        try:
                            px, py = float(point[0]), float(point[1])
                            if math.isfinite(px) and math.isfinite(py):
                                known_positions.append((px, py))
                        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
                            continue
            separated = position is not None and all(
                math.hypot(position[0] - p[0], position[1] - p[1]) >= 32
                for p in known_positions)
            placement_conflict = bool(normal_place and not separated)
            if force_place or separated:
                self.pending = dict(step=step, inventory=inventory, position=position,
                                    site=None if force_place else placement_site)
                cmd["place_bomb"] = 1
                if force_place:
                    # One stationary attempt: the engine rejects bombs within 24px
                    # of existing bombs and requires a 0->1 command edge.
                    self.emergency_attempted = True
                    cmd.update(forward=0.0, lateral=0.0, rotation=0.0)

        # Election and deadline policy belong to the controller.  This layer
        # only prevents a submission mid-placement or before command quieting.
        submit = (submission_allowed and not self.submitted and self.pending is None
                  and quiet_frames >= 2 and not resolved_now)
        if submit:
            self.submitted = True
            cmd["place_bomb"] = 0
        status = dict(identifier=self.identifier, step=step, inventory=inventory,
                      pending=self.pending is not None,
                      placements=tuple(self.success_positions), result=self.last_result,
                      placement_conflict=placement_conflict,
                      attempt_failed=attempt_failed,
                      attempt_confirmed=attempt_confirmed,
                      emergency_place_attempt=bool(force_place and cmd["place_bomb"]))
        return MissionDecision(cmd, submit, status)
