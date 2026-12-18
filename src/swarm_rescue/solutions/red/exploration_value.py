# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Comparable, prospective exploration value for a *small* set of goals.

No hidden map or simulator truth is used. Both the incumbent and challengers
are evaluated at the same time, from the current position and belief grid.
The previous travel effort is sunk cost, not a switching penalty.
"""
from __future__ import annotations

import math
import numpy as np


def balanced_exploration_region(size, identifier):
    """Equal-area 4-by-2 responsibility for the eight-carrier final format."""
    width, height = map(float, size)
    column, row = int(identifier) % 4, int(identifier) // 4
    return (-width / 2 + column * width / 4,
            -height / 2 + row * height / 2,
            -width / 2 + (column + 1) * width / 4,
            -height / 2 + (row + 1) * height / 2, True)


def in_owned_region(point, region):
    if region is None:
        return True
    xmin, ymin, xmax, ymax, inside = region
    p = np.asarray(point)
    return bool((xmin <= p[0] <= xmax and ymin <= p[1] <= ymax) == inside)


def predicted_observations(grid, target, wall_bonus=0.45, radius=145., rays=32,
                           include_unknown=False):
    """Count *currently unknown* potential observations, ray-occluded by known walls.

    This is a predicted value on the acquired belief, not actual future truth.
    The wall bonus rewards unknown cells adjacent to *measured* walls, not
    unseen wall positions. A small low-coverage reward represents revisits.
    """
    center = np.asarray(target, dtype=float)
    unknown = grid.seen <= 0
    y0, x0 = grid.index(center)
    if grid.logodds[y0, x0] > .7:
        return (0., 0., 0.) if include_unknown else (0., 0.)
    gathered = set()
    steps = max(1, int(radius/grid.cell))
    for angle in np.linspace(-math.pi, math.pi, rays, endpoint=False):
        heading = np.array([math.cos(angle), math.sin(angle)])
        for k in range(1, steps+1):
            y, x = grid.index(center + k*grid.cell*heading)
            if (y, x) in gathered:
                continue
            if grid.logodds[y, x] > .7:
                break
            gathered.add((y, x))
    if not gathered:
        return (0., 0., 0.) if include_unknown else (0., 0.)
    ys, xs = np.asarray(sorted(gathered), dtype=int).T
    # New map evidence has primary value; revisit opportunities cannot
    # dominate unexplored areas just because they are open and near.
    map_gain = float(np.count_nonzero(unknown[ys, xs])
                     + .28*np.sum(np.maximum(0., .8-grid.coverage[ys, xs])))
    known_walls = grid.logodds > .7
    adjacent = np.zeros_like(known_walls, dtype=bool)
    adjacent[1:, :] |= known_walls[:-1, :]
    adjacent[:-1, :] |= known_walls[1:, :]
    adjacent[:, 1:] |= known_walls[:, :-1]
    adjacent[:, :-1] |= known_walls[:, 1:]
    wall_gain = float(np.count_nonzero(unknown[ys, xs] & adjacent[ys, xs]))
    value = (map_gain, wall_bonus*wall_gain)
    return value + (int(np.count_nonzero(unknown[ys, xs])),) if include_unknown else value


def route_cost(grid, start, goal, speed=7.5, limit=3000):
    """Estimate future route time from this step, not Euclidean distance.

    The planner is the same geometry engine used by execution. Reachability is
    checked at the destination, since approach=True may return partial paths.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    # Candidate queries must not overwrite the active route's diagnostic
    # status/geometry flag if the incumbent is retained unchanged.
    saved = (grid.last_astar_status, grid.last_refined, getattr(grid, 'last_narrow', False))
    try:
        path = grid.astar(start, goal, limit=limit, approach=False)
    finally:
        grid.last_astar_status, grid.last_refined, grid.last_narrow = saved
    if not path or np.linalg.norm(np.asarray(path[-1])-goal) > max(17., grid.cell*1.6):
        return None
    points = np.vstack((start, np.asarray(path)))
    segments = np.diff(points, axis=0)
    length = float(np.linalg.norm(segments, axis=1).sum())
    valid = [v for v in segments if np.linalg.norm(v) > 1.e-6]
    # A turn contributes only a small future settling cost, never an arbitrary
    # penalty for past progress or the number of rasterised path cells.
    turn = 0.
    for a, b in zip(valid, valid[1:]):
        dot = float(np.clip(a @ b/(np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.))
        turn += math.acos(dot)/math.pi
    unseen = np.mean([grid.seen[grid.index(p)] <= 0 for p in path]) if path else 0.
    steps = length/max(speed, 1.) + 2.0*turn
    return max(1., steps), float(unseen)


def evaluate_candidate(grid, current_position, goal, peers, wall_bonus=.45,
                       observation_steps=10., speed=7.5, limit=3000):
    route = route_cost(grid, current_position, goal, speed=speed, limit=limit)
    if route is None:
        return None
    travel, unknown_fraction = route
    map_gain, wall_gain, unknown_gain = predicted_observations(
        grid, goal, wall_bonus=wall_bonus, include_unknown=True)
    # Peers' last received targets are stale suggestions, not authoritative
    # actual positions. Discount potential duplicates rather than excluding.
    overlap = 1.
    for peer in peers.values():
        peer_goal = peer.get('goal')
        if peer_goal is None:
            continue
        try:
            distance = float(np.linalg.norm(np.asarray(peer_goal, float)-goal))
        except (ValueError, TypeError):
            continue
        overlap *= 1. - .4*math.exp(-.5*(distance/100.)**2)
    probability = 1. - .20*unknown_fraction
    gain = probability*overlap*(map_gain+wall_gain)
    duration = travel+observation_steps
    # Utility has interpretable units: predicted new observation equivalents
    # per future step. No unrelated legacy score scales are compared.
    return dict(utility=gain/duration, gain=gain, travel=travel,
                unknown_gain=unknown_gain,
                map_gain=map_gain, wall_gain=wall_gain,
                unknown_fraction=unknown_fraction)



def worth_switch(incumbent_utility, candidate_utility, candidate_gain,
                 candidate_travel, margin=.18, switch_steps=5.):
    """Comparable future-rate improvement beyond uncertainty + transition.

    Historical flight time is *not* in the decision. The gain and travel
    inputs are from the current prospective evaluation of the challenger.
    """
    expected_duration = candidate_travel+10.
    transition_loss = candidate_gain*switch_steps/(
        expected_duration*(expected_duration+switch_steps))
    return candidate_utility > incumbent_utility*(1.+margin)+transition_loss

def select_exploration_goal(grid, position, frontier, incumbent, peers, *,
                            region=None, max_challengers=5, margin=.18,
                            switch_steps=5., wall_bonus=.45, require_new=False,
                            verified_only=False):
    """Re-evaluate a stable incumbent and ≤4 ranked challenger goals.

    margin is a relative error tolerance for approximate gain. switch_steps
    prices the *future* control transition. Both were screened over multiple
    noisy offline utility sequences, not treated as competition-optimal.
    """
    position = np.asarray(position, dtype=float)
    # The legacy top-15 list often contains several points in one frontier
    # pocket. Keep strong local alternatives but reserve slots for genuinely
    # different regions. Otherwise refined scoring never sees a better site.
    goals = []
    pool = [np.asarray(g, dtype=float) for g in frontier
            if in_owned_region(g, region)]
    for candidate in pool[:2]:
        if not any(np.linalg.norm(candidate-v)<grid.cell for v in goals):
            goals.append(candidate)
    for candidate in pool[2:]:
        if len(goals)>=max_challengers:
            break
        if all(np.linalg.norm(candidate-v)>=max(60.,3*grid.cell) for v in goals):
            goals.append(candidate)
    for candidate in pool:
        if len(goals)>=max_challengers:
            break
        if not any(np.linalg.norm(candidate-v)<grid.cell for v in goals):
            goals.append(candidate)
    incumbent_ok = (incumbent is not None and in_owned_region(incumbent, region)
                    and not grid.blocked(False)[grid.index(incumbent)])
    if incumbent_ok:
        old = np.asarray(incumbent, dtype=float)
        if not any(np.linalg.norm(old-v)<grid.cell for v in goals):
            goals.append(old)
    records = []
    for goal in goals:
        result = evaluate_candidate(grid, position, goal, peers, wall_bonus=wall_bonus)
        if result is not None and (not require_new or result['unknown_gain'] > 0):
            records.append((goal, result))
    if not records:
        if verified_only:
            return None, 'no_reachable_information', None
        return (np.asarray(incumbent, float), 'no_verified_challenger', None) if incumbent_ok else (
            np.asarray(frontier[0], float), 'legacy_fallback', None) if frontier else (None, 'empty', None)
    best_goal, best = max(records, key=lambda row: row[1]['utility'])
    old_row = next(((g, r) for g, r in records
                    if incumbent_ok and np.linalg.norm(g-old)<grid.cell), None)
    if old_row is not None:
        old_value = old_row[1]['utility']
        if not worth_switch(old_value, best['utility'], best['gain'],
                            best['travel'], margin=margin,
                            switch_steps=switch_steps):
            return old_row[0], 'keep_marginal_gain', old_row[1]
        if np.linalg.norm(best_goal-old_row[0])<grid.cell:
            return old_row[0], 'keep_best', old_row[1]
    return best_goal, ('replace_higher_gain' if old_row is not None else 'new'), best
