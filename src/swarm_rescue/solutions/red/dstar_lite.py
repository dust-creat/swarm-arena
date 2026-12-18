# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Persistent D* Lite on the ordinary empty-drone navigation graph.

Cells, masks and costs are caller supplied. No simulator state is accessed.
"""
import heapq
import math

import numpy as np

MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0),
         (1, 1), (1, -1), (-1, 1), (-1, -1))
ROOT2 = math.sqrt(2.)


def _distance(a, b):
    dr, dc = abs(a[0]-b[0]), abs(a[1]-b[1])
    return max(dr, dc) + (ROOT2-1.)*min(dr, dc)


class DStarLite:
    def __init__(self, shape):
        self.shape = tuple(map(int, shape))
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError('Expected positive two-dimensional grid shape')
        self.blocked = self.unknown = None
        self.goal = self.start = None
        self.g = self.rhs = None
        self.km = 0.
        self.heap = []
        self.open = {}
        self.serial = 0
        self.stats = dict(calls=0, resets=0, expanded=0, changed_cells=0,
                          direct_paths=0, queue_reuses=0, compactions=0)
        self.last_expanded = 0
        self.last_changed = 0

    def _inside(self, c):
        return 0 <= c[0] < self.shape[0] and 0 <= c[1] < self.shape[1]

    def _neighbors(self, c):
        for dr, dc in MOVES:
            n = c[0]+dr, c[1]+dc
            if self._inside(n):
                yield n

    def _cost(self, a, b):
        if self.blocked[a] or self.blocked[b]:
            return math.inf
        dr, dc = b[0]-a[0], b[1]-a[1]
        if dr and dc and (self.blocked[a[0]+dr, a[1]] or
                          self.blocked[a[0], a[1]+dc]):
            return math.inf
        return (ROOT2 if dr and dc else 1.) + .4*bool(self.unknown[b])

    def _key(self, c):
        value = min(self.g[c], self.rhs[c])
        if not math.isfinite(value):
            return math.inf, math.inf
        # Equivalent octile sums arrive through different arithmetic orders.
        # Without a common priority representation, a ~1e-14 error in key[0]
        # defeats the essential key[1] tie break and can stop repair early.
        # Only queue priorities are normalized; graph costs/g/rhs stay exact.
        return round(value + _distance(self.start, c) + self.km, 9), round(value, 9)

    def _consistent(self, c):
        a, b = self.g[c], self.rhs[c]
        return a == b or (math.isfinite(a) and math.isfinite(b)
                          and abs(a-b) <= 1.e-10)

    def _push(self, c, key=None):
        key = self._key(c) if key is None else key
        self.serial += 1
        self.open[c] = (key, self.serial)
        heapq.heappush(self.heap, (*key, self.serial, *c))

    def _peek(self):
        while self.heap:
            k1, k2, serial, r, c = self.heap[0]
            if self.open.get((r, c), (None, None))[1] == serial:
                return k1, k2
            heapq.heappop(self.heap)
        return math.inf, math.inf

    def _update(self, c):
        previous = self.rhs[c]
        if c != self.goal:
            self.rhs[c] = (math.inf if self.blocked[c] else
                           min((self._cost(c, n)+self.g[n]
                                for n in self._neighbors(c)), default=math.inf))
        self._queue(c, previous == self.rhs[c])

    def _queue(self, c, unchanged=False):
        # A moving start only makes an old key a lower bound (triangle
        # inequality). Leave that entry for the normal lazy key repair when
        # neither g nor rhs changed, instead of appending another stale entry.
        # Callers that change g must remove c from open before calling here.
        if unchanged and c in self.open and not self._consistent(c):
            self.stats['queue_reuses'] += 1
            return
        self.open.pop(c, None)
        if not self._consistent(c):
            self._push(c)

    def _compact(self):
        if len(self.heap) > max(1024, 4*len(self.open)):
            self.heap = [(*key, serial, *c) for c, (key, serial) in self.open.items()]
            heapq.heapify(self.heap)
            self.stats['compactions'] += 1

    def _direct_path(self, start, goal):
        # JPS-X's homogeneous-space observation gives a cheaper certificate
        # here: a known, legal octile route attains the global lower bound.
        # Try both orders around corners. Mixed-cost routes require repair.
        for diagonal_first in (True, False):
            c, path = start, [start]
            while c != goal:
                dr, dc = goal[0]-c[0], goal[1]-c[1]
                sy, sx = int(dr > 0)-int(dr < 0), int(dc > 0)-int(dc < 0)
                if not diagonal_first and abs(dr) != abs(dc):
                    if abs(dr) > abs(dc):
                        sx = 0
                    else:
                        sy = 0
                n = c[0]+sy, c[1]+sx
                if self.unknown[n] or not math.isfinite(self._cost(c, n)):
                    break
                path.append(n)
                c = n
            if c == goal:
                return path
        return None

    def _reset(self, start, goal, blocked, unknown):
        self.start, self.goal = start, goal
        self.blocked, self.unknown = blocked.copy(), unknown.copy()
        self.g = np.full(self.shape, math.inf)
        self.rhs = np.full(self.shape, math.inf)
        self.rhs[goal] = 0.
        self.km = 0.
        self.heap.clear()
        self.open.clear()
        self._push(goal)
        self.stats['resets'] += 1

    def plan(self, blocked, unknown, start_cell, goal_cell, limit=5000):
        blocked = np.asarray(blocked, dtype=bool)
        unknown = np.asarray(unknown, dtype=bool)
        if blocked.shape != self.shape or unknown.shape != self.shape:
            raise ValueError('Navigation mask shape changed')
        start, goal = tuple(start_cell), tuple(goal_cell)
        if (len(start) != 2 or len(goal) != 2
                or any(not isinstance(v, (int, np.integer)) for v in start+goal)
                or not self._inside(start) or not self._inside(goal)):
            return [], 'unsupported'
        self.stats['calls'] += 1
        self.last_expanded = self.last_changed = 0
        if self.goal != goal:
            self._reset(start, goal, blocked, unknown)
        else:
            self.km += _distance(self.start, start)
            self.start = start
            changed = ((self.blocked != blocked) |
                       ((self.unknown != unknown) & ~blocked))
            self.last_changed = int(changed.sum())
            self.stats['changed_cells'] += self.last_changed
            self.blocked, self.unknown = blocked.copy(), unknown.copy()
            if self.last_changed:
                # A changed corner affects diagonal edges whose endpoints are
                # neighboring cells, in addition to direct incident edges.
                affected = np.zeros(self.shape, bool)
                padded = np.pad(changed, 1)
                for dr in range(3):
                    for dc in range(3):
                        affected |= padded[dr:dr+self.shape[0], dc:dc+self.shape[1]]
                for r, c in np.argwhere(affected):
                    self._update((int(r), int(c)))
        if blocked[start] or blocked[goal]:
            self._compact()
            return [], 'unsupported'
        direct = self._direct_path(start, goal)
        if direct is not None:
            self.stats['direct_paths'] += 1
            self._compact()
            return direct, 'reached'
        while self._peek() < self._key(start) or not self._consistent(start):
            if self.last_expanded >= max(0, int(limit)):
                self._compact()
                return [], 'limit'
            if not self.open:
                self._compact()
                return [], 'unreachable'
            k1, k2, serial, r, c = heapq.heappop(self.heap)
            u = r, c
            self.open.pop(u)
            old_key = k1, k2
            if old_key < self._key(u):
                self._push(u)
                continue
            self.last_expanded += 1
            self.stats['expanded'] += 1
            if self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for p in self._neighbors(u):
                    if p != self.goal:
                        previous = self.rhs[p]
                        self.rhs[p] = min(previous, self._cost(p, u)+self.g[u])
                        self._queue(p, previous == self.rhs[p])
            else:
                self.g[u] = math.inf
                self._update(u)
                for p in self._neighbors(u):
                    self._update(p)
        if not math.isfinite(self.g[start]):
            self._compact()
            return [], 'unreachable'
        path, visited = [start], {start}
        while path[-1] != goal:
            u = path[-1]
            candidates = [(self._cost(u, n)+self.g[n], n)
                          for n in self._neighbors(u)]
            value, n = min(candidates, default=(math.inf, None))
            if not math.isfinite(value) or n in visited:
                self._compact()
                return [], 'unreachable'
            path.append(n)
            visited.add(n)
        # Lazy queue entries are private stale versions; compact without
        # changing any live key when updates outnumber consumed entries.
        self._compact()
        return path, 'reached'
