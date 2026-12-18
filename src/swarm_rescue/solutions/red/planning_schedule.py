# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Observed execution budget and bounded sensor-map exchange release.

Coverage remains sensor-derived. Eight-drone missions may release after an
assembly exchange dwell when a received majority or measured budget permits.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from swarm_rescue.simulation.utils.constants import RANGE_COMMUNICATION


class ObservedClock:
    """Estimate routine frame cost without treating planning stalls as normal.

    Wall-clock remaining time always decreases even during an ignored spike.
    After a short median bootstrap, a single smoothed scalar tracks normal
    frames; a streak counter detects genuinely persistent throughput changes.
    No quantile window, block averages, or multi-stage pessimism is retained.
    """

    def __init__(self, max_samples=96, min_samples=12):
        # Keep the historical constructor and sec_per_step call signatures.
        self._last = None
        self._normal = None
        self._bootstrap = []
        self._spike_streak = 0
        self.min_samples = max(1, int(min_samples))

    def observe(self, step, elapsed_wall):
        if not (math.isfinite(float(elapsed_wall)) and int(step) >= 0):
            return
        point = (int(step), float(elapsed_wall))
        if self._last is None:
            self._last = point
            return
        last_step, last_wall = self._last
        if point[0] < last_step or point[1] < last_wall:
            self._last = point
            self._normal = None
            self._bootstrap.clear()
            self._spike_streak = 0
            return
        if point[0] == last_step:
            return
        sample = (point[1] - last_wall) / (point[0] - last_step)
        self._last = point
        if not math.isfinite(sample) or sample <= 0:
            return
        if self._normal is None:
            self._bootstrap.append(sample)
            if len(self._bootstrap) >= self.min_samples:
                ranked = sorted(self._bootstrap)
                n = len(ranked)
                self._normal = (ranked[n // 2] if n % 2 else
                                .5 * (ranked[n // 2 - 1] + ranked[n // 2]))
                self._bootstrap.clear()
            return
        if sample > 2.0 * self._normal:
            self._spike_streak += 1
            # An isolated 53-frame Map10 stall is not normal throughput.
            # Sustained slowdown for >=96 frames is a new operating regime.
            if self._spike_streak < 96:
                return
            sample = min(sample, 2.0 * self._normal)
        else:
            self._spike_streak = 0
        rate = .08 if sample >= self._normal else .06
        self._normal += rate * (sample - self._normal)

    @property
    def ready(self):
        return self._normal is not None

    def sec_per_step(self, quantile=None):
        # quantile kept as a no-op argument for historical callers.
        return float(self._normal) if self.ready else None

    def available_steps(self, step, max_steps, wall_elapsed, wall_limit):
        steps = max(0., float(max_steps) - float(step))
        if wall_limit is None:
            return steps
        remaining_seconds = max(0., float(wall_limit) - float(wall_elapsed))
        if remaining_seconds == 0:
            return 0.
        normal = self.sec_per_step()
        if normal is None or normal <= 0:
            return steps
        return min(steps, remaining_seconds / normal)


@dataclass(frozen=True)
class MissionTiming:
    # These are two travel-speed scenarios, NOT statistically calibrated
    # confidence bounds on entire mission completion time.
    typical_steps: float
    slow_steps: float
    path_coverage: float  # fraction of primary site legs with an observed route
    primary_count: int
    assigned_count: int


class SchedulePolicy:
    """Validate executable missions and estimate assembly fallback budgets.

    The typical/slow speeds are retained only for the <=3-drone forced
    assembly fallback. They are not used to decide ordinary drone-0 release.
    """

    def __init__(self, *, speed_typical=4.381246, speed_slow=2.464792,
                 explore_interval=150, max_steps=5400, wall_limit=180.0):
        if not 0 < speed_slow <= speed_typical:
            raise ValueError("Invalid physical travel speed calibration")
        self.typical_speed = float(speed_typical)
        self.slow_speed = float(speed_slow)
        self.explore_interval = max(1, int(explore_interval))
        self.max_steps = int(max_steps)
        self.wall_limit = wall_limit
        self.clock = ObservedClock()

    def assembly_release(self, step, assembly_started, wall_elapsed, *, members,
                         quorum, map_diagonal, max_steps):
        """Allow map exchange before releasing; retain an execution reserve.

        Uses received member presence and measured clock only. The 96-frame
        dwell is an exchange opportunity, not proof that every tile arrived.
        """
        if assembly_started is None or step - assembly_started < 96:
            return False
        available = self.clock.available_steps(step, max_steps, wall_elapsed,
                                               self.wall_limit)
        reserve = 2.0 * float(map_diagonal) / self.slow_speed + 150.0
        majority = members >= quorum
        return bool(majority or (self.clock.ready and available <= reserve))

    @staticmethod
    def coverage_ready(known_fraction, threshold):
        """Observed coverage is the sole normal-release condition."""
        return (math.isfinite(float(known_fraction))
                and float(known_fraction) >= float(threshold))

    @staticmethod
    def viable(packet):
        if not isinstance(packet, dict):
            return False
        primary = packet.get('primary_count', 0)
        sites = packet.get('sites', ())
        if not isinstance(primary, int) or primary <= 0:
            return False
        return (isinstance(sites, (tuple, list))
                and sum(bool(s[5]) and float(s[3]) > 0 for s in sites[:primary])
                >= 1)

    def estimate_duration(self, packet, positions, route_length=None,
                          radio_radius=float(RANGE_COMMUNICATION), leader_id=0, launch_anchor=None):
        """Estimate the parallel makespan from executable plan ownership.

        `route_length(start,finish)` returns (length_px, route_verified) from
        the *observed* local nav map. None estimates the Euclidean lower bound
        and marks it unverified rather than inventing a walkable path.
        """
        if not self.viable(packet):
            return MissionTiming(math.inf, math.inf, 0., 0, 0)
        positions = dict(positions or {})
        leader = positions.get(leader_id)
        schedules = {}
        covered = 0
        assigned = 0
        count = 0
        for site in packet['sites']:
            if not site[5] or site[3] <= 0:
                continue
            count += 1
            owner = int(site[4])
            target = (float(site[1]), float(site[2]))
            previous, total = schedules.get(owner, (
                positions.get(owner, launch_anchor), 0.))
            if previous is None:
                # No measured starting position: the plan timing is an
                # unverified lower bound, not an invented map-diagonal trip.
                distance = 0.
                verified = False
            else:
                euclidean = math.dist(previous, target)
                result = route_length(previous, target) if route_length else None
                if result is None:
                    distance, verified = euclidean, False
                else:
                    distance, verified = max(euclidean, float(result[0])), bool(result[1])
            covered += int(verified)
            assigned += 1
            # Only an actually announced plan can be transferred; if a peer
            # is far from the leader, permit time to establish radio contact.
            if owner not in schedules and owner != leader_id and leader is not None and previous is not None:
                radio_gap = max(0., math.dist(leader, previous) - radio_radius)
                total += radio_gap
            schedule_length = total + distance
            schedules[owner] = (target, schedule_length)
        if not schedules:
            return MissionTiming(math.inf, math.inf, 0., count, 0)
        longest = max(total for _, total in schedules.values())
        # Two control frames per placed bomb: command edge + inventory ACK.
        # Parallel makespan includes the longest owner's place count.
        longest_placements = max(sum(1 for s in packet['sites']
                                     if s[5] and s[3] > 0 and s[4] == owner)
                                 for owner in schedules)
        return MissionTiming(longest / self.typical_speed + 2 * longest_placements,
                             longest / self.slow_speed + 2 * longest_placements,
                             covered / max(1, assigned), count, assigned)

