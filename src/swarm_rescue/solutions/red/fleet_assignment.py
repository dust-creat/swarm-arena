# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Bounded fleet route improvement on the observed navigation graph."""
import itertools
import math
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def navigation_costs(walkable, points, width, height, resolution):
    """8-neighbour known-free distances; no diagonal corner cutting.

    Blocked, unknown or disconnected endpoints remain infinite. Snapping a
    blocked endpoint across a nearby wall would invent a traversable route.
    """
    free = np.asarray(walkable, dtype=bool)
    h, w = free.shape
    ids = np.arange(h*w).reshape(h, w)
    endpoints = []
    offsets = []
    for x, y in points:
        r = math.floor((height/2-y)/resolution)
        c = math.floor((x+width/2)/resolution)
        if not (0 <= r < h and 0 <= c < w) or not free[r, c]:
            endpoints.append(None)
            offsets.append(0.)
        else:
            endpoints.append(int(ids[r, c]))
            offsets.append(0.)
    graph = _navigation_graph(free, resolution)
    result = np.full((len(points), len(points)), np.inf)
    valid = [i for i, node in enumerate(endpoints) if node is not None]
    if valid:
        paths = dijkstra(graph, directed=False, indices=[endpoints[i] for i in valid])
        for row, i in enumerate(valid):
            for j in valid:
                result[i, j] = paths[row, endpoints[j]] + offsets[i]+offsets[j]
    np.fill_diagonal(result, 0.)
    return result


def _navigation_graph(free, resolution):
    h, w = free.shape
    ids = np.arange(h*w).reshape(h, w)
    rows, cols, values = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), min(h, h-dr)
        c0, c1 = max(0, -dc), min(w, w-dc)
        a = free[r0:r1, c0:c1]
        valid = a & free[r0+dr:r1+dr, c0+dc:c1+dc]
        if dr and dc:
            valid &= free[r0+dr:r1+dr, c0:c1] & free[r0:r1, c0+dc:c1+dc]
        a_ids = ids[r0:r1, c0:c1][valid]
        b_ids = ids[r0+dr:r1+dr, c0+dc:c1+dc][valid]
        rows.extend((a_ids, b_ids)); cols.extend((b_ids, a_ids))
        values.extend((np.full(len(a_ids), math.hypot(dr, dc)*resolution),)*2)
    return coo_matrix((np.concatenate(values),
                        (np.concatenate(rows), np.concatenate(cols))), shape=(h*w, h*w)).tocsr()


def navigation_distance_field(walkable, start_cell, resolution):
    """Observed 8-neighbour route length in pixels; blocked endpoints stay inf."""
    free = np.asarray(walkable, dtype=bool)
    if free.ndim != 2 or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError('Expected a 2-D mask and positive finite resolution')
    r, c = map(int, start_cell)
    if not (0 <= r < free.shape[0] and 0 <= c < free.shape[1]) or not free[r, c]:
        return np.full(free.shape, np.inf)
    graph = _navigation_graph(free, resolution)
    return dijkstra(graph, directed=False, indices=r*free.shape[1]+c).reshape(free.shape)


def improve_routes(owners, costs, team_size, max_passes=8):
    """Keep quotas fixed; best order per carrier, then improving pair swaps.

    Costs index aircraft starts first, then sites. Infinite routes are compared
    by count before finite length, so an unreachable leg is never hidden.
    """
    started = time.perf_counter()
    routes = [[i for i, owner in enumerate(owners) if owner == d] for d in range(team_size)]
    def score(d, route):
        nodes = [d]+[team_size+i for i in route]
        legs = [costs[a,b] for a,b in zip(nodes, nodes[1:])]
        return sum(not math.isfinite(v) for v in legs), sum(v for v in legs if math.isfinite(v))
    def best(d, route):
        # Competition capacity is two. Preserve bounded work for other setups.
        candidates = itertools.permutations(route) if len(route) <= 3 else (tuple(route), tuple(reversed(route)))
        return list(min(candidates, key=lambda p: (score(d,p), p)))
    def total(routes):
        scores = [score(d,r) for d,r in enumerate(routes)]
        return tuple(sum(v[k] for v in scores) for k in (0,1))
    before = total(routes)
    routes = [best(d,r) for d,r in enumerate(routes)]
    for _ in range(max_passes):
        changed = False
        for a in range(team_size):
            for b in range(a+1, team_size):
                old = tuple(sum(v[k] for v in (score(a,routes[a]),score(b,routes[b]))) for k in (0,1))
                for i in range(len(routes[a])):
                    for j in range(len(routes[b])):
                        ra, rb = routes[a].copy(), routes[b].copy()
                        ra[i], rb[j] = rb[j], ra[i]
                        ra, rb = best(a,ra), best(b,rb)
                        new = tuple(sum(v[k] for v in (score(a,ra),score(b,rb))) for k in (0,1))
                        if new < old:
                            routes[a], routes[b], old = ra, rb, new
                            changed = True
        if not changed:
            break
    return routes, dict(initial_unreachable=before[0], initial_distance=before[1],
                        optimized_unreachable=total(routes)[0], optimized_distance=total(routes)[1],
                        optimization_seconds=time.perf_counter()-started,
                        method='bounded_pair_exchange')
