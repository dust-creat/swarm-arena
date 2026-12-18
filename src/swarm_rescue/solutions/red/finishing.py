# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Fleet bomb-completion gossip and the submission trigger.

Submission no longer requires the fleet to rendezvous at the map centre.  Each
drone reports the bit ``bombs_done`` through the normal communicator, peers
relay the union. The final map still follows the explicit priority windows:
completed drones in the finish circle, then connected completed drones outside,
then the emergency tier. On No-Com maps the drones still converge on a shared,
radio-confirmed rendezvous from the bomb plan.
"""
from __future__ import annotations

import math


class FleetFinishCoordinator:
    """Sensor/communication-only fleet completion state."""

    PROTOCOL = "red-fleet-finish-v2"
    MAX_MESSAGE_AGE = 20

    def __init__(self, identifier, team_size, size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self.size = (float(size[0]), float(size[1]))
        if (not 0 <= self.identifier < self.team_size or self.team_size <= 0
                or not all(math.isfinite(v) and v > 0 for v in self.size)):
            raise ValueError("invalid fleet finishing configuration")
        self.done_mask = 0
        self.submit_ready = False
        self.stats = dict(packets=0, done_merges=0, submit_ready_adoptions=0)

    @property
    def full_mask(self):
        return (1 << self.team_size) - 1

    def set_local_done(self, done):
        if done:
            self.done_mask |= 1 << self.identifier

    def receive(self, peer_states, step):
        for state in peer_states:
            packet = state.get("finish_sync")
            if not isinstance(packet, dict):
                continue
            if packet.get("protocol") != self.PROTOCOL:
                continue
            source = packet.get("source")
            stamp = packet.get("step")
            mask = packet.get("done_mask")
            if (type(source) is not int or type(stamp) is not int
                    or type(mask) is not int):
                continue
            if not (0 <= source < self.team_size and 0 <= mask <= self.full_mask):
                continue
            if not step - self.MAX_MESSAGE_AGE <= stamp <= step:
                continue
            merged = self.done_mask | mask
            if merged != self.done_mask:
                self.done_mask = merged
                self.stats["done_merges"] += 1
            if packet.get("submit_ready") is True and not self.submit_ready:
                self.submit_ready = True
                self.stats["submit_ready_adoptions"] += 1

    def packet(self, step):
        self.stats["packets"] += 1
        return {"protocol": self.PROTOCOL, "source": self.identifier,
                "step": int(step), "done_mask": int(self.done_mask),
                "submit_ready": bool(self.submit_ready)}

    def diagnostics(self):
        return dict(fleet_protocol=self.PROTOCOL, done_mask=self.done_mask,
                    full_mask=self.full_mask, submit_ready=self.submit_ready,
                    **self.stats)
