# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Single red-team coordination protocol for plan, finish and submission state.

The protocol deliberately separates *communication state* from motion.  It
uses only normal teammate messages.  A shared rendezvous anchor is learned
from the first fully connected fleet cluster (the normal starting condition),
so no world-coordinate such as map centre is assumed to be radio-safe.
"""
from __future__ import annotations

import math
import numpy as np


class FleetCoordination:
    PROTOCOL = "red-coordination-v1"
    MAX_MESSAGE_AGE = 24

    def __init__(self, identifier, team_size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        if not 0 <= self.identifier < self.team_size:
            raise ValueError("invalid fleet coordination identity")
        self.full_mask = (1 << self.team_size) - 1
        self.anchor = None
        self.anchor_source = None
        self.plan_epoch = -1
        self.plan_digest = None
        self.plan_ack_mask = 0
        self.done_mask = 0
        self.submit_epoch = -1
        self.submitter = None
        self.stats = {
            "packets": 0,
            "anchor_adoptions": 0,
            "plan_ack_merges": 0,
            "done_merges": 0,
            "submitter_adoptions": 0,
        }

    @staticmethod
    def _point(value):
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            return None
        try:
            point = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None
        return point if np.all(np.isfinite(point)) else None

    def observe_direct_cluster(self, position, peer_states, step):
        """Leader fixes the rendezvous anchor at the first full direct cluster."""
        if self.anchor is not None or self.identifier != 0:
            return
        own = np.asarray(position, dtype=float)
        if own.shape != (2,) or not np.all(np.isfinite(own)):
            return
        latest = {}
        for state in peer_states:
            try:
                source = int(state["identifier"])
                stamp = int(state["step"])
            except (KeyError, TypeError, ValueError):
                continue
            if source == self.identifier or not 0 <= source < self.team_size:
                continue
            if not step - 2 <= stamp <= step:
                continue
            point = self._point(state.get("p"))
            if point is not None:
                latest[source] = point
        if len(latest) != self.team_size - 1:
            return
        points = [own] + [latest[source] for source in sorted(latest)]
        self.anchor = np.mean(np.stack(points), axis=0)
        self.anchor_source = 0

    def observe_plan(self, plan):
        if not isinstance(plan, dict):
            return
        epoch = plan.get("epoch")
        digest = plan.get("digest")
        if type(epoch) is not int or not isinstance(digest, str) or not digest:
            return
        identity = (epoch, digest)
        current = (self.plan_epoch, self.plan_digest)
        if self.plan_digest is None or identity != current:
            if self.plan_digest is not None and epoch < self.plan_epoch:
                return
            self.plan_epoch, self.plan_digest = identity
            self.plan_ack_mask = 0
        self.plan_ack_mask |= 1 << self.identifier

    def set_local_done(self, done):
        if done:
            self.done_mask |= 1 << self.identifier

    @property
    def plan_fully_acked(self):
        return self.plan_digest is not None and self.plan_ack_mask == self.full_mask

    @property
    def fleet_done(self):
        return self.done_mask == self.full_mask

    def assign_submitter(self, identifier):
        """Only leader creates a new fleet-wide submission assignment."""
        if self.identifier != 0 or type(identifier) is not int:
            return False
        if not 0 <= identifier < self.team_size:
            return False
        if self.submitter == identifier:
            return False
        self.submit_epoch += 1
        self.submitter = identifier
        return True

    def receive(self, peer_states, step):
        for state in peer_states:
            packet = state.get("coord_sync") if isinstance(state, dict) else None
            if not isinstance(packet, dict) or packet.get("protocol") != self.PROTOCOL:
                continue
            source = packet.get("source")
            stamp = packet.get("step")
            if type(source) is not int or type(stamp) is not int:
                continue
            if not 0 <= source < self.team_size or not step - self.MAX_MESSAGE_AGE <= stamp <= step:
                continue

            anchor = self._point(packet.get("anchor"))
            if (self.anchor is None and packet.get("anchor_source") == 0
                    and anchor is not None):
                self.anchor = anchor.copy()
                self.anchor_source = 0
                self.stats["anchor_adoptions"] += 1

            epoch = packet.get("plan_epoch")
            digest = packet.get("plan_digest")
            ack = packet.get("plan_ack_mask")
            if type(epoch) is int and isinstance(digest, str) and type(ack) is int:
                if 0 <= ack <= self.full_mask:
                    if self.plan_digest is None or epoch > self.plan_epoch:
                        self.plan_epoch, self.plan_digest = epoch, digest
                        self.plan_ack_mask = ack
                    elif epoch == self.plan_epoch and digest == self.plan_digest:
                        merged = self.plan_ack_mask | ack
                        if merged != self.plan_ack_mask:
                            self.plan_ack_mask = merged
                            self.stats["plan_ack_merges"] += 1

            done = packet.get("done_mask")
            if type(done) is int and 0 <= done <= self.full_mask:
                merged = self.done_mask | done
                if merged != self.done_mask:
                    self.done_mask = merged
                    self.stats["done_merges"] += 1

            submit_epoch = packet.get("submit_epoch")
            submitter = packet.get("submitter")
            if (type(submit_epoch) is int and type(submitter) is int
                    and 0 <= submitter < self.team_size
                    and submit_epoch > self.submit_epoch):
                self.submit_epoch = submit_epoch
                self.submitter = submitter
                self.stats["submitter_adoptions"] += 1

    def packet(self, step, submit_candidates=()):
        self.stats["packets"] += 1
        return {
            "protocol": self.PROTOCOL,
            "source": self.identifier,
            "step": int(step),
            "anchor": (None if self.anchor is None
                       else (float(self.anchor[0]), float(self.anchor[1]))),
            "anchor_source": self.anchor_source,
            "plan_epoch": int(self.plan_epoch),
            "plan_digest": self.plan_digest,
            "plan_ack_mask": int(self.plan_ack_mask),
            "done_mask": int(self.done_mask),
            "submit_epoch": int(self.submit_epoch),
            "submitter": self.submitter,
            "submit_candidates": tuple(submit_candidates),
        }

    def diagnostics(self):
        return {
            "protocol": self.PROTOCOL,
            "anchor": None if self.anchor is None else tuple(map(float, self.anchor)),
            "plan_epoch": self.plan_epoch,
            "plan_digest": self.plan_digest,
            "plan_ack_mask": self.plan_ack_mask,
            "plan_full_mask": self.full_mask,
            "plan_fully_acked": self.plan_fully_acked,
            "done_mask": self.done_mask,
            "done_full_mask": self.full_mask,
            "fleet_done": self.fleet_done,
            "submit_epoch": self.submit_epoch,
            "submitter": self.submitter,
            **self.stats,
        }
