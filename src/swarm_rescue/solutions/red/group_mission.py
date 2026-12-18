# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Local, communication-only component election and immutable multi-plan gossip.

There is no simulator-wide membership oracle: a drone learns edges solely from
its current received messages and bounded, time-stamped neighbor reports.
The same component deterministically elects its lowest identifier. A separate
plan book makes already issued *group* missions survivable after partitions
merge; it never rolls back an observed bomb placement.
"""
from __future__ import annotations

import math


def assembly_quorum(team_size):
    """Requested 6/8 release rule; retains the original 4/5 threshold."""
    return (3 * int(team_size) + 3) // 4


class GroupMissionCoordinator:
    """Discover currently connected radio components through short-lived edge gossip."""

    EDGE_AGE = 6  # enough for at most four hops at one message per simulation step

    def __init__(self, identifier, team_size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self._edges = {}
        self._statuses = {}
        self.members = (self.identifier,)
        self.leader = self.identifier

    def _accept_status(self, record, step):
        if not isinstance(record, dict):
            return
        source, stamp = record.get('identifier'), record.get('step')
        if (type(source) is not int or not 0 <= source < self.team_size
                or type(stamp) is not int or not step - 24 <= stamp <= step):
            return
        point = record.get('p')
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, IndexError, ValueError, OverflowError):
            return
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        inventory = record.get('inventory')
        if type(inventory) is not int or inventory < 0:
            inventory = None
        placements = []
        for entry in (record.get('placements') or ())[:2]:
            try:
                px, py = float(entry[0]), float(entry[1])
            except (TypeError, IndexError, ValueError, OverflowError):
                continue
            if math.isfinite(px) and math.isfinite(py):
                placements.append((px, py))
        status = dict(identifier=source, step=stamp, p=(x,y),
                      inventory=inventory, placements=tuple(placements))
        mission = record.get('bomb_mission')
        if isinstance(mission, dict) and 'position' in mission:
            status['bomb_mission'] = mission
        older = self._statuses.get(source)
        if older is None or stamp >= older['step']:
            self._statuses[source] = status

    def observe(self, peer_states, step, disabled=False, local_status=None):
        step = int(step)
        if local_status is not None:
            self._accept_status(local_status, step)
        if not disabled:
            for state in peer_states:
                if not isinstance(state, dict):
                    continue
                self._accept_status(state, step)
                group_states = state.get('group_states')
                if isinstance(group_states, (tuple, list)):
                    for entry in group_states[:self.team_size]:
                        self._accept_status(entry, step)
                sender, stamp = state.get('identifier'), state.get('step')
                if (type(sender) is not int or sender == self.identifier
                        or not 0 <= sender < self.team_size
                        or type(stamp) is not int or not step - 2 <= stamp <= step):
                    continue
                edge = tuple(sorted((self.identifier, sender)))
                self._edges[edge] = step
                gossip = state.get('group_links')
                if not isinstance(gossip, (tuple, list)):
                    continue
                for entry in gossip[:self.team_size * (self.team_size - 1) // 2]:
                    if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                        continue
                    a, b, seen = entry
                    if (type(a) is not int or type(b) is not int or type(seen) is not int
                            or not 0 <= a < b < self.team_size
                            or not step - self.EDGE_AGE <= seen <= step):
                        continue
                    key = (a, b)
                    self._edges[key] = max(self._edges.get(key, -1), seen)
        self._edges = {edge: stamp for edge, stamp in self._edges.items()
                       if step - stamp <= self.EDGE_AGE}
        self._statuses = {source: status for source, status in self._statuses.items()
                          if step - status['step'] <= 24}
        # A disabled radio cannot take part in any live connected component;
        # stale remote evidence is not a substitute for a real contact.
        if disabled:
            self.members = (self.identifier,)
        else:
            reached = {self.identifier}
            while True:
                next_reached = set(reached)
                for (a, b), stamp in self._edges.items():
                    if a in reached:
                        next_reached.add(b)
                    if b in reached:
                        next_reached.add(a)
                if next_reached == reached:
                    break
                reached = next_reached
            self.members = tuple(sorted(reached))
        self.leader = self.members[0]
        return self.members

    def packet(self):
        return [[a, b, stamp] for (a, b), stamp in sorted(self._edges.items())]

    def status_packet(self):
        return [self._statuses[i] for i in sorted(self._statuses)]

    def peer_states(self, direct_peers=()):
        direct = {state.get('identifier') for state in direct_peers
                  if isinstance(state, dict)}
        return [state for identifier, state in sorted(self._statuses.items())
                if identifier != self.identifier and identifier not in direct]

    @property
    def mask(self):
        return sum(1 << member for member in self.members)


class MissionPlanBook:
    """Keep one immutable, validated mission per issuer; merge only own unspent duty.

    Plans from different partitions are not interchangeable site indices. The
    local runner chooses a single plan for its remaining inventory while
    retaining and forwarding the other plans. Already completed positions are
    globally excluded by the placement planner, even after a plan switch.
    """

    def __init__(self, identifier, team_size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self.plans = {}

    def receive(self, packets, planner, viable):
        for packet in packets:
            if not planner.validate_plan(packet) or not viable(packet):
                continue
            source = packet['source']
            old = self.plans.get(source)
            if old is None or (packet['epoch'], packet['step'], packet['digest']) > (
                    old['epoch'], old['step'], old['digest']):
                self.plans[source] = packet

    def advertise(self):
        # At most team_size packets: no unbounded cross-partition history.
        return [self.plans[source] for source in sorted(self.plans)]

    def _rank(self, packet):
        mask = packet.get('member_mask')
        count = (mask.bit_count() if type(mask) is int and
                 0 <= mask < (1 << self.team_size) else 1)
        # Any operational majority outranks a weak solo/fragment proposal.
        # Among majority plans, the FIRST published valid mission wins: a
        # late full-team packet must not reset drones already executing
        # an earlier quorum mission. Among minority plans the
        # larger measured component has the more informative map.
        majority = count >= assembly_quorum(self.team_size)
        return ((2, -packet['step'], count, -packet['source'], -packet['epoch'])
                if majority else
                (1, count, -packet['step'], -packet['source'], -packet['epoch']))

    def select(self, current, planner, peer_states, local_positions, completed,
               inventory, pending=False, failed=()):
        if pending and current is not None:
            return current
        if inventory <= 0:
            return current
        def eligible(packet):
            return planner.choose_site(
                packet, self.identifier, peer_states, local_positions,
                failed if current is packet else ()) is not None
        candidates = [packet for packet in self.plans.values() if eligible(packet)]
        if current is not None and eligible(current) and all(
                packet.get('digest') != current.get('digest') for packet in candidates):
            candidates.append(current)
        if not candidates:
            return current
        best = max(candidates, key=self._rank)
        # Do not oscillate between equal-size plans merely because a delayed
        # gossip packet arrived; ranking already uses fixed issue timestamps.
        return best
