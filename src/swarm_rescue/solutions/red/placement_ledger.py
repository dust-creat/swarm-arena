# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Confirmed placement events retained across radio outages and forwarded by peers.

The bounded record set is independent of live peer-state freshness.  Each
carrier can confirm at most two successful placements per simulation round.
"""
import math


class PlacementLedger:
    MAX_PACKET_EVENTS = 4

    def __init__(self, identifier, team_size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self._events = {}
        self._fresh = []
        self._cursor = 0

    def _insert(self, event):
        try:
            owner, ordinal, x, y = event
            if (type(owner) is not int or type(ordinal) is not int
                    or not 0 <= owner < self.team_size or not 0 <= ordinal < 2):
                return None
            x, y = float(x), float(y)
            if not math.isfinite(x) or not math.isfinite(y):
                return None
        except (TypeError, ValueError, OverflowError):
            return None
        key = (owner, ordinal)
        if key in self._events:
            return None
        self._events[key] = (x, y)
        self._fresh.append(key)
        return (owner, ordinal, x, y)

    def observe_local(self, positions):
        newly_seen = []
        for index, position in enumerate(positions):
            if index >= 2:
                break
            if (new := self._insert((self.identifier, index, *position))) is not None:
                newly_seen.append(new)
        return tuple(newly_seen)

    def receive(self, peer_states):
        newly_seen = []
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            for event in state.get('placement_events', ()):
                if (new := self._insert(event)) is not None:
                    newly_seen.append(new)
            # A direct peer's confirmed list also upgrades older branch packets
            # that do not yet advertise placement_events.  Relayed entries have
            # stable origin/sequence IDs in placement_events instead.
            source = state.get('identifier')
            if type(source) is int and 0 <= source < self.team_size:
                for ordinal, point in enumerate(state.get('placements', ())):
                    if ordinal >= 2:
                        break
                    try:
                        new = self._insert((source, ordinal, point[0], point[1]))
                    except (TypeError, IndexError, KeyError):
                        continue
                    if new is not None:
                        newly_seen.append(new)
        return tuple(newly_seen)

    def positions(self):
        return tuple(self._events[key] for key in sorted(self._events))

    def packet(self):
        """Prioritize new events and rotate through the small durable history.

        Every known record is rebroadcast within ceil(16 / 4) control frames,
        even after its original owner leaves direct communication range.
        """
        keys = sorted(self._events)
        if not keys:
            return ()
        chosen = []
        while self._fresh and len(chosen) < self.MAX_PACKET_EVENTS:
            key = self._fresh.pop(0)
            if key not in chosen:
                chosen.append(key)
        for offset in range(len(keys)):
            if len(chosen) >= self.MAX_PACKET_EVENTS:
                break
            key = keys[(self._cursor + offset) % len(keys)]
            if key not in chosen:
                chosen.append(key)
        self._cursor = (self._cursor + self.MAX_PACKET_EVENTS) % len(keys)
        return tuple((owner, ordinal, *self._events[(owner, ordinal)])
                     for owner, ordinal in chosen)
