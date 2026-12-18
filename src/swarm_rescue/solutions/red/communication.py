# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""No-Com rendezvous from *observed* radio availability.

Nothing here reads the simulator's zone objects, hidden map, other drones, or
true poses. Positions come from the same estimated pose used for navigation.
A disabled-sample bounding box is an *interior witness*, not a guessed full
rectangle: it must never be used to assert that an unsampled point is safe.
"""
from __future__ import annotations

import math


class CommunicationCoordinator:
    """Bounded radio-state gossip, safe rendezvous and plan-delivery ACKs."""

    SAMPLE_SPACING = 45.0
    MAX_SAMPLES = 18
    EXIT_MARGIN = 55.0  # clear the radio-disabler boundary, not just its edge
    EXIT_STALL_STEPS = 50
    EXIT_PROGRESS = 10.0

    def __init__(self, identifier, team_size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self.outage_seen = False
        self.disabled = False
        self.last_safe = None
        self.safe = []
        self.blocked = []
        self.home = None  # immutable leader launch anchor, radio-confirmed
        self.hub = None   # latest better radio-confirmed leader rendezvous
        self.plan_digest = None
        self.ack_mask = 0
        self.stats = dict(entries=0, exits=0, relayed_samples=0, hub_updates=0)
        self._observed = False
        self._exit_source = None
        self._exit_target = None
        self._exit_best_distance = math.inf
        self._exit_progress_step = -1
        self._exit_rejected = {}
        self._exit_failures = {}
        self._exit_recovery_until = -1
        self.stats['exit_retargets'] = 0

    @staticmethod
    def _point(value):
        # EKF poses are numpy array slices, while wire packets are lists.
        if value is None or isinstance(value, (str, bytes)):
            return None
        try:
            if len(value) != 2:
                return None
        except TypeError:
            return None
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError, OverflowError):
            return None
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None

    def _insert(self, items, position):
        point = self._point(position)
        if point is None:
            return False
        if any(math.dist(point, other) < self.SAMPLE_SPACING for other in items):
            return False
        items.append(point)
        if len(items) > self.MAX_SAMPLES:
            # Retain spatially dispersed evidence rather than only recent scans.
            items.pop(1 if len(items) > 2 else 0)
        return True

    def observe(self, position, disabled, step):
        point = self._point(position)
        if point is None:
            return
        disabled = bool(disabled)
        if self._observed and disabled != self.disabled:
            if disabled:
                self.stats['entries'] += 1
                if self.last_safe is not None:
                    self._insert(self.safe, self.last_safe)
            else:
                self.stats['exits'] += 1
        if self._observed and disabled != self.disabled:
            if disabled:
                self._exit_source = self._exit_target = None
                self._exit_recovery_until = -1
            elif self._exit_target is not None:
                # One radio-on sample near the edge is not enough: continue
                # the already planned outward motion briefly before parking.
                self._exit_recovery_until = int(step) + 20
        self._observed = True
        self.disabled = disabled
        self.outage_seen |= disabled
        if disabled:
            self._insert(self.blocked, point)
        else:
            self.last_safe = point
            self._insert(self.safe, point)
            if self.identifier == 0:
                if self.home is None:
                    self.home = point
                # A point nearer the centre is useful on maps whose centre
                # remains radio-enabled. The immutable home remains a rendezvous
                # recovery anchor for robots unable to hear the update.
                if (self.hub is None or math.dist(point, (0., 0.)) + 60
                        < math.dist(self.hub[1], (0., 0.))):
                    self.hub = (int(step), point)
                    self.stats['hub_updates'] += 1

    def receive(self, peer_states):
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            packet = state.get('comm_sync')
            if not isinstance(packet, dict) or packet.get('v') != 1:
                continue
            if packet.get('outage') is True:
                self.outage_seen = True
            for name, dest in (('safe', self.safe), ('blocked', self.blocked)):
                entries = packet.get(name)
                if not isinstance(entries, (tuple, list)):
                    continue
                for point in entries[:self.MAX_SAMPLES]:
                    self.stats['relayed_samples'] += int(self._insert(dest, point))
            home = self._point(packet.get('home'))
            if packet.get('hub_source') == 0 and home is not None and self.home is None:
                self.home = home
            hub = packet.get('hub')
            if (isinstance(hub, (list, tuple)) and len(hub) == 2
                    and type(hub[0]) is int and self._point(hub[1]) is not None
                    and (self.hub is None or hub[0] > self.hub[0])):
                # A relayed hub is valid only if it originated with leader 0;
                # the sender may be a different drone forwarding its packet.
                if packet.get('hub_source') == 0:
                    self.hub = (hub[0], self._point(hub[1]))
                    self.stats['hub_updates'] += 1
            ack = packet.get('plan_ack')
            if (isinstance(ack, (tuple, list)) and len(ack) == 2
                    and isinstance(ack[0], str) and type(ack[1]) is int
                    and ack[0] == self.plan_digest):
                self.ack_mask |= ack[1] & ((1 << self.team_size) - 1)

    def set_plan(self, packet):
        digest = packet.get('digest') if isinstance(packet, dict) else None
        if not isinstance(digest, str) or not digest:
            return
        if digest != self.plan_digest:
            self.plan_digest, self.ack_mask = digest, 0
        self.ack_mask |= 1 << self.identifier  # only after actual adoption

    def packet(self):
        return dict(v=1, outage=bool(self.outage_seen),
                    safe=[list(p) for p in self.safe],
                    blocked=[list(p) for p in self.blocked],
                    home=(list(self.home) if self.home is not None else None),
                    hub=([self.hub[0], list(self.hub[1])]
                         if self.hub is not None else None),
                    hub_source=(0 if self.hub is not None else None),
                    plan_ack=([self.plan_digest, self.ack_mask]
                              if self.plan_digest else None))

    def candidates(self, position, prefer_home=False):
        """Radio-confirmed points in useful order; caller checks reachability."""
        point = self._point(position)
        if point is None:
            return []
        nearest = sorted(self.safe, key=lambda p: math.dist(point, p))
        if self.disabled:
            # First exit via a measured safe point; only then go to the hub.
            return nearest
        target = (self.home if prefer_home else
                  self.hub[1] if self.hub is not None else self.home)
        primary = [target] if target is not None else []
        recovery = [self.home] if self.home is not None and self.home not in primary else []
        return primary + recovery + [p for p in nearest if p not in primary + recovery]

    def exit_waypoint(self, position, step, candidates=None):
        """Maintain a radio-exit target until *measured* reception returns.

        Safe observations immediately outside a zone can be within the old
        35px arrival tolerance of a disabled drone. Continue 55px past the
        observed safe sample in the outward direction. This is a *navigation*
        waypoint, not an assertion that the extrapolated point is radio-safe.
        A non-progressing exit switches to another observed safe sample.
        """
        if not self.disabled:
            return None
        point = self._point(position)
        if point is None:
            return None
        step = int(step)
        if (self._exit_target is not None and candidates is not None
                and self._exit_source not in candidates):
            # The through-zone objective was abandoned after repeated stalls;
            # do not keep chasing its cached extrapolated waypoint.
            self._exit_source = self._exit_target = None
        if self._exit_target is not None:
            distance = math.dist(point, self._exit_target)
            if distance <= self._exit_best_distance - self.EXIT_PROGRESS:
                self._exit_best_distance = distance
                self._exit_progress_step = step
            elif step - self._exit_progress_step >= self.EXIT_STALL_STEPS:
                source = self._exit_source
                self._exit_rejected[source] = step + 100
                self._exit_failures[source] = self._exit_failures.get(source, 0) + 1
                self._exit_source = self._exit_target = None
                self.stats['exit_retargets'] += 1
            if self._exit_target is not None:
                return self._exit_target
        options = self.candidates(point) if candidates is None else candidates
        options = [self._point(candidate) for candidate in options]
        options = [candidate for candidate in options if candidate is not None]
        available = [candidate for candidate in options
                     if self._exit_rejected.get(candidate, -1) <= step]
        if not available:
            # All observed exits failed: retry the nearest with the next bounded
            # attempt rather than silently treating a disabled device as ready.
            available = options
        if not available:
            return None
        safe = min(available, key=lambda p: math.dist(point, p))
        outward = (safe[0] - point[0], safe[1] - point[1])
        length = math.hypot(*outward)
        if length < 1.0:
            # At an estimated safe point but still physically disabled. Use a
            # different observed safe sample if available, never park here.
            alternate = [p for p in available if math.dist(point, p) >= 1.0]
            if not alternate:
                return None
            safe = min(alternate, key=lambda p: math.dist(point, p))
            outward = (safe[0] - point[0], safe[1] - point[1])
            length = math.hypot(*outward)
        self._exit_source = safe
        margin = self.EXIT_MARGIN + min(2, self._exit_failures.get(safe, 0)) * 35.0
        self._exit_target = (safe[0] + outward[0] / length * margin,
                             safe[1] + outward[1] / length * margin)
        self._exit_best_distance = math.dist(point, self._exit_target)
        self._exit_progress_step = step
        return self._exit_target

    def recovery_waypoint(self, position, step):
        """Briefly finish the outward exit motion after radio first recovers."""
        if self.disabled or self._exit_recovery_until < int(step):
            return None
        point = self._point(position)
        if point is None or self._exit_target is None:
            return None
        if math.dist(point, self._exit_target) <= 18.0:
            self._exit_recovery_until = -1
            self._exit_source = self._exit_target = None
            return None
        return self._exit_target

    def exit_failed(self, source):
        """Has the current through-zone contact destination repeatedly stalled?"""
        point = self._point(source)
        return point is not None and self._exit_failures.get(point, 0) >= 2

    def rendezvous(self, position, prefer_home=False):
        candidates = self.candidates(position, prefer_home=prefer_home)
        return candidates[0] if candidates else None

    @property
    def blocked_envelope(self):
        if not self.blocked:
            return None
        return (min(p[0] for p in self.blocked),
                min(p[1] for p in self.blocked),
                max(p[0] for p in self.blocked),
                max(p[1] for p in self.blocked))

    def all_acknowledged(self):
        return self.plan_digest is not None and self.ack_mask == (1 << self.team_size) - 1
