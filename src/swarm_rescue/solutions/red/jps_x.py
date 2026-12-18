# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""JPS-X: conservative, exact-cost symmetry-pruned jump search for XF red.

The search contract is the original BeliefGrid.astar() contract. On ordinary
8-connected grid cells it uses diagonal-first canonical JPS pruning and skips
whole straight runs in homogeneous 3x3 neighbourhoods. It does **not** apply
standard JPS pruning across changes in occupancy, per-cell unknown penalties,
temporary exclusions, or movement-state transitions. At those cells all legal
successors are expanded by the *same engine*. Carrying and narrow-passage
constraints use the original state-space successor rules without jump pruning.

Safety: every jump is a sequence of legal original grid moves, its edge cost is
the exact sum of their costs, and its reconstructed result includes every cell.
The old reference A* is included under tests/ only for differential validation.
"""
from __future__ import annotations

import heapq
import math
import numpy as np

# Neighbour order matches the former A*; index order for heading is separate.
MOVES = ((0, 1), (0, -1), (1, 0), (-1, 0),
         (1, 1), (1, -1), (-1, 1), (-1, -1))
HEADINGS = ((0, 1), (1, 1), (1, 0), (1, -1),
            (0, -1), (-1, -1), (-1, 0), (-1, 1))
HEADING_INDEX = {move: i for i, move in enumerate(HEADINGS)}
ROOT2 = math.sqrt(2.0)


def octile(a, b):
    dy = abs(a[0] - b[0])
    dx = abs(a[1] - b[1])
    return max(dx, dy) + (ROOT2 - 1.0) * min(dx, dy)


def homogeneous_open(blocked, unseen):
    """Cells whose entire 3x3 neighbourhood has the same cost and is open.

    Only in this proven-symmetric patch is canonical JPS successor pruning
    performed. All edges crossing its boundary remain available for expansion.
    """
    result = np.zeros(blocked.shape, bool)
    if min(blocked.shape) < 3:
        return result
    core = ~blocked
    center = unseen[1:-1, 1:-1]
    interior = core[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            patch = np.s_[1 + dy:blocked.shape[0] - 1 + dy,
                          1 + dx:blocked.shape[1] - 1 + dx]
            interior &= core[patch] & (unseen[patch] == center)
    result[1:-1, 1:-1] = interior
    return result


def natural_directions(incoming):
    """Diagonal-first canonical directions in an obstacle-free 3x3 patch.

    A cardinal predecessor has exactly one canonical continuation. A diagonal
    predecessor may continue diagonally or turn onto either forward axis.
    These are the standard natural successor sets for 8-way JPS.
    """
    dy, dx = incoming
    if not dy or not dx:
        return (incoming,)
    return ((dy, dx), (dy, 0), (0, dx))


class JPSXPlanner:
    """One replacement path search engine; no production reference-A* fallback."""

    def __init__(self, grid):
        self.grid = grid

    def plan(self, start, goal, loaded=False, limit=5000, narrow=False,
             avoid=(), allow_narrow=True, footprint=None, approach=False):
        grid = self.grid
        grid.last_narrow = narrow
        grid.last_astar_status = "unreachable"
        # These masks have exactly the original XF policy, including the
        # original start-cell permission and disposal exclusion.
        blocked = grid.blocked(loaded and not narrow) if footprint is None else footprint.copy()
        blocked |= grid.disposal_mask()
        a, b = grid.index(start), grid.index(goal)
        escape = bool(loaded and blocked[a])
        body_blocked = grid.blocked(False) if escape else blocked
        excluded = grid.avoid_mask(np.asarray(start), avoid)
        blocked |= excluded
        body_blocked = body_blocked | excluded
        walls = grid.logodds > .7
        blocked[a] = False
        clearance_cache = {}

        def clearance(c):
            if c not in clearance_cache:
                y0, y1 = max(0, c[0]-4), min(grid.shape[0], c[0]+5)
                x0, x1 = max(0, c[1]-4), min(grid.shape[1], c[1]+5)
                ys, xs = np.nonzero(walls[y0:y1, x0:x1])
                clearance_cache[c] = (min(16., float(np.min(
                    (ys+y0-c[0])**2 + (xs+x0-c[1])**2))) if len(ys) else 16.)
            return clearance_cache[c]

        # Original near-goal snapping is required for bomb sites just inside
        # obstacles. If no snap exists and approach=True we seek the nearest
        # reachable cell rather than immediately declaring failure.
        if blocked[b]:
            alternatives = [(np.linalg.norm(grid.point((y, x)) - goal), (y, x))
                            for y in range(max(1, b[0]-3), min(grid.shape[0]-1, b[0]+4))
                            for x in range(max(1, b[1]-3), min(grid.shape[1]-1, b[1]+4))
                            if not blocked[y, x]]
            if not alternatives:
                if not approach:
                    if loaded and not narrow and allow_narrow and not walls[b] and not excluded[b]:
                        return grid.astar(start, goal, True, limit=18000, narrow=True, avoid=avoid)
                    return []
            else:
                b = min(alternatives)[1]

        oriented = []
        if narrow:
            for dy, dx in HEADINGS:
                mask = blocked.copy()
                scale = max(1, round(42/grid.cell/(ROOT2 if dx and dy else 1)))
                for sign in (-1, 1):
                    oy, ox = sign*dy*scale, sign*dx*scale
                    y0, y1 = max(0, -oy), min(grid.shape[0], grid.shape[0]-oy)
                    x0, x1 = max(0, -ox), min(grid.shape[1], grid.shape[1]-ox)
                    mask[y0+oy:y1+oy, x0+ox:x1+ox] |= walls[y0:y1, x0:x1]
                oriented.append(mask)

        # Only the ordinary position-state uses JPS pruning. In narrow and
        # escape states the original direction / clearance state is retained.
        unknown = grid.seen == 0
        simple = homogeneous_open(blocked, unknown) if not narrow else None
        unknown_cost = .8 if loaded else .4
        # If every traversable cell is unknown, each step must also pay the
        # unknown penalty. The minimum number of steps is max(dx,dy), so this
        # stronger heuristic is still admissible and consistent. Do not apply
        # it on mixed-visibility maps, which may contain cheap known corridors.
        uniform_unknown = bool(np.all(unknown[~blocked]))
        sy, sx = grid.shape

        def legal_step(c, escape_steps, heading, dy, dx):
            y, x = c
            ny, nx = y+dy, x+dx
            if ny < 0 or nx < 0 or ny >= sy or nx >= sx:
                return None
            n = ny, nx
            if excluded[n]:
                return None
            exiting = escape_steps >= 0
            if blocked[n] and (not exiting or escape_steps >= 8
                               or body_blocked[n] or clearance(n) < clearance(c)):
                return None
            corner_mask = body_blocked if exiting else blocked
            if dx and dy and (corner_mask[y+dy, x] or corner_mask[y, x+dx]):
                return None
            nh = HEADING_INDEX[(dy, dx)] if narrow else -1
            if narrow:
                if oriented[nh][n]:
                    return None
                if heading >= 0 and heading != nh:
                    change = (nh-heading+4) % 8-4
                    if abs(change) > 2:
                        return None
                    sign = 1 if change > 0 else -1
                    if any(oriented[(heading+sign*k) % 8][c]
                           for k in range(1, abs(change)+1)):
                        return None
            next_escape = escape_steps+1 if exiting and blocked[n] else -1
            return (n, next_escape, nh)

        def cost_to(n, dy, dx, exiting_blocked=False):
            return (ROOT2 if dy and dx else 1.) + (unknown_cost if unknown[n] else 0.) + (2. if exiting_blocked else 0.)

        initial = (a, 0 if escape else -1, -1)
        costs = {initial: 0.}
        parent = {}  # dest_state -> (prev_state, dy, dx, number_of_grid_steps)
        incoming = {}  # dest_state -> last (dy,dx) direction
        heap = [(0., initial)]
        closed = set()
        nearest_distance = math.inf
        # Closest candidate may be in the interior of a jump, not only a heap
        # node. Store the reconstructable parent + partial straight segment.
        closest = (initial, 0, 0, 0)
        halfx, halfy = grid.size[0]/2, grid.size[1]/2
        cell_size = grid.cell
        gx, gy = float(goal[0]), float(goal[1])

        def consider(base_state, c, dy=0, dx=0, steps=0):
            nonlocal nearest_distance, closest
            if not approach:
                return
            px = (c[1]+.5)*cell_size-halfx
            py = (c[0]+.5)*cell_size-halfy
            dist2 = (px-gx)**2 + (py-gy)**2
            if dist2 < nearest_distance:
                nearest_distance = dist2
                closest = (base_state, dy, dx, steps)

        def reconstruct(state):
            cells = [state[0]]
            while state != initial:
                before, dy, dx, steps = parent[state]
                y, x = before[0]
                for i in range(steps-1, -1, -1):
                    cells.append((y+dy*i, x+dx*i))
                state = before
            return [grid.point(c) for c in reversed(cells)]

        def reconstruct_closest():
            base, dy, dx, steps = closest
            route = reconstruct(base)
            y, x = base[0]
            route.extend(grid.point((y+i*dy, x+i*dx)) for i in range(1, steps+1))
            return route

        visited = jumps = skipped = 0
        # A jump is legal only after verifying each skipped cell is homogeneous.
        # Thus per-cell unknown weights are never averaged or ignored.
        while heap and visited < limit:
            _, state = heapq.heappop(heap)
            if state in closed:
                continue
            closed.add(state)
            c, escape_steps, heading = state
            visited += 1
            consider(state, c)
            if c == b:
                grid.last_astar_status = "reached"
                self._record_stats(visited, jumps, skipped)
                return reconstruct(state)

            entering_from_escape = (state in parent and parent[state][0][1] >= 0)
            can_prune = (not narrow and escape_steps == -1
                         and not entering_from_escape and state in incoming
                         and simple[c])
            dirs = natural_directions(incoming[state]) if can_prune else MOVES
            for dy, dx in dirs:
                nxt = legal_step(c, escape_steps, heading, dy, dx)
                if nxt is None:
                    continue
                n, nescape, nh = nxt
                g = costs[state] + cost_to(n, dy, dx, escape_steps >= 0 and blocked[n])
                steps = 1
                # Cardinal jump. In the homogeneous interior all lateral
                # successors are symmetry-dominated by a diagonal-first path.
                # Stop before a cost/obstacle boundary, at the goal, or at the
                # arbitrary safety cap. Diagonal moves are kept one-cell long
                # because their cardinal offshoots are necessary for optimum.
                if (not narrow and escape_steps == -1 and nescape == -1
                        and (dy == 0 or dx == 0)):
                    while n != b and simple[n] and steps < 64:
                        nn = (n[0]+dy, n[1]+dx)
                        if (nn[0] < 0 or nn[1] < 0 or nn[0] >= sy or nn[1] >= sx
                                or blocked[nn] or excluded[nn]):
                            break
                        consider(state, n, dy, dx, steps)
                        n = nn
                        steps += 1
                        g += cost_to(n, dy, dx)
                    if steps > 1:
                        jumps += 1
                        skipped += steps-1
                        nxt = (n, -1, -1)

                consider(state, n, dy, dx, steps)
                if g < costs.get(nxt, math.inf):
                    costs[nxt] = g
                    parent[nxt] = (state, dy, dx, steps)
                    incoming[nxt] = (dy, dx)
                    h = octile(n, b)
                    if uniform_unknown:
                        h += unknown_cost * max(abs(n[0]-b[0]), abs(n[1]-b[1]))
                    heapq.heappush(heap, (g+h, nxt))

        grid.last_astar_status = "limit" if heap and visited >= limit else "unreachable"
        self._record_stats(visited, jumps, skipped)
        if approach:
            return reconstruct_closest()
        if loaded and not narrow and allow_narrow:
            return grid.astar(start, goal, True, limit=18000, narrow=True, avoid=avoid)
        return []

    def _record_stats(self, visited, jumps, skipped):
        stats = self.grid.planning_stats
        stats['jpsx_expanded'] = stats.get('jpsx_expanded', 0) + visited
        stats['jpsx_jumps'] = stats.get('jpsx_jumps', 0) + jumps
        stats['jpsx_skipped_cells'] = stats.get('jpsx_skipped_cells', 0) + skipped
