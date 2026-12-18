# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Subcell clearance route refinement; no narrow-task or cardinal-motion mode.

The regular JPS-X grid is intentionally left as the fast global search. When
its cell-centre discretisation disconnects an observed corridor, refine on
an edge-aligned 2x lattice. Both levels use the same robot footprint and
occupied-cell *square* geometry; there is no collision-unsafe zero inflation.
"""
from __future__ import annotations

import heapq
import math
import numpy as np


class FineClearanceRoute:
    def __init__(self, grid, body_margin=11.5):
        self.grid = grid
        self.body_margin = body_margin
        self.last_expanded = 0

    def _inflate_nodes(self, cells, margin, shape):
        """Mark lattice nodes inside the Minkowski-expanded occupied squares."""
        marked = np.zeros(shape, bool)
        ys, xs = np.nonzero(cells)
        if not len(ys):
            return marked
        step = self.grid.cell / 2.
        radius = math.ceil(margin / step) + 2
        for dy in range(-radius, radius + 3):
            ey = max(0, -dy, dy - 2) * step
            if ey > margin:
                continue
            for dx in range(-radius, radius + 3):
                ex = max(0, -dx, dx - 2) * step
                if ex * ex + ey * ey > margin * margin:
                    continue
                ny, nx = 2 * ys + dy, 2 * xs + dx
                valid = ((ny >= 0) & (nx >= 0) &
                         (ny < shape[0]) & (nx < shape[1]))
                marked[ny[valid], nx[valid]] = True
        return marked

    def _lattice(self):
        grid = self.grid
        shape = (2 * grid.shape[0] + 1, 2 * grid.shape[1] + 1)
        walls = grid.logodds > .7
        # Disposal is not an ordinary destructible wall. Its existing
        # exclusion already incorporates a separate, task-specific margin.
        hard = walls | grid.disposal_mask()
        mask = self._inflate_nodes(hard, self.body_margin, shape)
        # Original world-map boundary is solid, including the entire hull.
        edge = math.ceil(self.body_margin / (grid.cell / 2.))
        mask[:edge, :] = True
        mask[-edge:, :] = True
        mask[:, :edge] = True
        mask[:, -edge:] = True
        # Unknown near known walls requires extra map uncertainty allowance.
        observed = (grid.seen > 0) & (grid.logodds < -.3)
        fy, fx = np.indices(shape)
        original_y = np.minimum(fy // 2, grid.shape[0] - 1)
        original_x = np.minimum(fx // 2, grid.shape[1] - 1)
        mask |= self._inflate_nodes(hard, 16., shape) & ~observed[original_y, original_x]
        return mask, observed[original_y, original_x]

    def plan(self, start, goal, limit=16000, approach=False):
        grid = self.grid
        mask, observed = self._lattice()
        h = grid.cell / 2.
        rows, cols = mask.shape

        def index(p):
            x = round((float(p[0]) + grid.size[0] / 2.) / h)
            y = round((float(p[1]) + grid.size[1] / 2.) / h)
            return max(0, min(rows - 1, y)), max(0, min(cols - 1, x))

        def point(c):
            return np.array([c[1] * h - grid.size[0] / 2.,
                             c[0] * h - grid.size[1] / 2.])

        a, b = index(start), index(goal)
        if mask[a]:
            # World pose can be offset from the inferred map; the first
            # waypoint must still be a physically free neighbour.
            options = [(math.hypot(y-a[0], x-a[1]), (y, x))
                       for y in range(max(0, a[0]-3), min(rows, a[0]+4))
                       for x in range(max(0, a[1]-3), min(cols, a[1]+4))
                       if not mask[y, x]]
            if not options:
                return [], 'unreachable'
            a = min(options)[1]
        if mask[b]:
            if not approach:
                return [], 'unreachable'
            options = [(np.linalg.norm(point((y,x))-goal), (y,x))
                       for y in range(max(0, b[0]-8), min(rows, b[0]+9))
                       for x in range(max(0, b[1]-8), min(cols, b[1]+9))
                       if not mask[y, x]]
            if not options:
                return [], 'unreachable'
            b = min(options)[1]
        moves = ((0,1), (0,-1), (1,0), (-1,0),
                 (1,1), (1,-1), (-1,1), (-1,-1))
        def heuristic(c):
            dy, dx = abs(c[0]-b[0]), abs(c[1]-b[1])
            return max(dy,dx) + (math.sqrt(2.)-1.)*min(dy,dx)

        costs = {a: 0.}
        parents = {}
        queue = [(heuristic(a), 0., a)]
        closest = a
        closest_h = heuristic(a)
        expanded = 0
        closed = set()
        while queue and expanded < limit:
            _, g, c = heapq.heappop(queue)
            if c in closed:
                continue
            closed.add(c)
            expanded += 1
            distance = heuristic(c)
            if distance < closest_h:
                closest_h, closest = distance, c
            if c == b:
                closest = b
                break
            y, x = c
            for dy, dx in moves:
                ny, nx = y+dy, x+dx
                if not (0 <= ny < rows and 0 <= nx < cols) or mask[ny,nx]:
                    continue
                if dy and dx and (mask[ny,x] or mask[y,nx]):
                    continue
                neighbour = (ny,nx)
                cost = g + math.hypot(dx,dy) + (0.5 if not observed[ny,nx] else 0.)
                if cost < costs.get(neighbour, math.inf):
                    costs[neighbour] = cost
                    parents[neighbour] = c
                    heapq.heappush(queue, (cost+heuristic(neighbour),cost,neighbour))
        self.last_expanded = expanded
        if closest != b and not approach:
            return [], 'limit' if queue else 'unreachable'
        route = [closest]
        while route[-1] != a:
            route.append(parents[route[-1]])
        route.reverse()
        # Do not skip subcell nodes across narrow bends here. The controller
        # shortens straight portions only with continuous swept-disk checks.
        return [point(cell) for cell in route], ('reached' if closest==b else
            'limit' if queue else 'unreachable')
