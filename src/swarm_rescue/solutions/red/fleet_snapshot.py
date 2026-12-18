# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Bounded, source-stamped position/inventory responses over teammate radio."""
import math


class FleetSnapshot:
    MAX_AGE = 24
    REQUEST_TTL = 240

    def __init__(self, identifier, team_size):
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self._request = None
        self._latest_request_step = -1
        self._records = {}

    def start(self, step):
        if self.identifier != 0:
            return False
        return self._accept_request((0, int(step)), int(step))

    def _accept_request(self, token, step):
        if (not isinstance(token, (list, tuple)) or len(token) != 2
                or type(token[0]) is not int or token[0] != 0
                or type(token[1]) is not int
                or not 0 <= token[1] <= step
                or step - token[1] > self.REQUEST_TTL
                or token[1] < self._latest_request_step):
            return False
        token = tuple(token)
        if token != self._request:
            self._request = token
            self._latest_request_step = token[1]
            self._records.clear()
        return True

    def active_request(self, step):
        token = self._request
        return token if token is not None and 0 <= step-token[1] <= self.REQUEST_TTL else None

    @staticmethod
    def _point(value):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None
        try:
            point = tuple(float(v) for v in value)
        except (TypeError, ValueError, OverflowError):
            return None
        return point if all(math.isfinite(v) for v in point) else None

    def _accept_record(self, record, step):
        if not isinstance(record, dict):
            return
        source, stamp = record.get('identifier'), record.get('step')
        token = record.get('request')
        if (type(source) is not int or not 0 <= source < self.team_size
                or type(stamp) is not int or not 0 <= stamp <= step
                or step-stamp > self.MAX_AGE
                or not isinstance(token, (list, tuple))
                or len(token) != 2 or any(type(v) is not int for v in token)
                or tuple(token) != self.active_request(step)):
            return
        if stamp < token[1]:
            return
        point = self._point(record.get('p'))
        inventory = record.get('inventory')
        placements = record.get('placements', ())
        if (point is None or type(inventory) is not int or inventory < 0
                or not isinstance(placements, (list, tuple)) or len(placements) > 2):
            return
        places = tuple(self._point(p) for p in placements)
        if any(p is None for p in places):
            return
        old = self._records.get(source)
        if old is None or stamp > old['step']:
            self._records[source] = dict(identifier=source, step=stamp, p=point,
                inventory=inventory, placements=places, request=tuple(token))

    def observe(self, peer_states, step, local_status, disabled=False):
        step = int(step)
        states = list(peer_states) if not disabled else []
        # Process requests before responses, irrespective of neighbor order.
        for state in states:
            payload = state.get('fleet_snapshot') if isinstance(state, dict) else None
            if isinstance(payload, dict):
                self._accept_request(payload.get('request'), step)
        for state in states:
            if not isinstance(state, dict):
                continue
            self._accept_record(state, step)
            payload = state.get('fleet_snapshot')
            if isinstance(payload, dict):
                records = payload.get('records')
                if isinstance(records, (list, tuple)):
                    for record in records[:self.team_size]:
                        self._accept_record(record, step)
        token = self.active_request(step)
        # Only a source can produce a response for its own current request.
        if (token is not None and isinstance(local_status, dict)
                and local_status.get('identifier') == self.identifier
                and local_status.get('step') == step):
            own = dict(local_status, request=token)
            self._accept_record(own, step)
        self._records = {i: r for i, r in self._records.items()
                         if 0 <= step-r['step'] <= self.MAX_AGE
                         and token is not None and r['request'] == token}

    def packet(self, step):
        token = self.active_request(step)
        records = [dict(r) for _, r in sorted(self._records.items())
                   if token is not None and r['request'] == token
                   and 0 <= step-r['step'] <= self.MAX_AGE]
        return dict(request=token, records=records)

    def peer_states(self, step):
        return [r for r in self.packet(step)['records'] if r['identifier'] != self.identifier]

    def summary(self, step):
        records = self.packet(step)['records']
        known = [r['identifier'] for r in records]
        token = self.active_request(step)
        return dict(known=known, missing=[i for i in range(self.team_size) if i not in known],
                    oldest_age=max((step-r['step'] for r in records), default=None),
                    request_step=token[1] if token is not None else None)
