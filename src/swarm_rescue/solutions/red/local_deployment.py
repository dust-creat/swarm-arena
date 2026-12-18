# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Independent, bounded deployment from each carrier's legally fused map."""
import json
import math
import time

import cv2
import numpy as np


# Fraction of the simulation horizon (Map10t3: 5400 steps -> step 875).
DEPLOYMENT_SIM_FRACTION = .16203703703703703
DEPLOYMENT_WALL_FRACTION = .42


def _claims(peers, identifier, step, plans=(), confirmed=(),
            fulfilled_tolerance=50., done_mask=0):
    """Reserve only unspent primary sites of lower-ID carriers.

    Full plans already travel in bomb_plans; live missions take precedence over
    their older planned destinations. Confirmed placements are never reserved.
    """
    states = {}
    for state in peers:
        if not isinstance(state, dict):
            continue
        owner, stamp = state.get('identifier'), state.get('step')
        if (type(owner) is not int or not 0 <= owner < identifier
                or type(stamp) is not int or not step - 24 <= stamp <= step):
            continue
        if owner not in states or stamp > states[owner]['step']:
            states[owner] = state

    by_owner = {packet['source']: packet for packet in plans
                if type(packet.get('source')) is int
                and 0 <= packet['source'] < identifier
                and packet.get('member_mask') == 1 << packet['source']}
    points = []
    for owner in sorted(states.keys() | by_owner.keys()):
        if done_mask & (1 << owner):
            continue
        state = states.get(owner, {})
        inventory = state.get('inventory')
        if type(inventory) is int and inventory == 0:
            continue
        planned = [tuple(map(float, site[1:3]))
                   for site in by_owner.get(owner, {}).get('sites', ())
                   if site[4] == owner and site[5]]
        mission = state.get('bomb_mission')
        active = mission.get('position') if isinstance(mission, dict) else None
        candidates = ([active] if active is not None else []) + planned
        limit = inventory if type(inventory) is int else len(planned) or len(candidates)
        reserved = []
        for point in candidates:
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, IndexError, ValueError, OverflowError):
                continue
            if (not math.isfinite(x) or not math.isfinite(y)
                    or any(math.dist((x, y), old) <= fulfilled_tolerance
                           for old in confirmed)
                    or any(math.dist((x, y), old) < 1. for old in reserved)):
                continue
            reserved.append((x, y))
            if len(reserved) >= limit:
                break
        points.extend(reserved)
    return points


def _reachable_origin(planner, free, position, blue_grid):
    """Find a nearby known-free seed without crossing a sensed wall.

    The placement grid includes the extra unknown-wall inflation; a drone can
    physically stand next to a wall while its sampled 8 px cell is blocked.
    This projection is only for identifying its planning component, never for
    moving the drone or marking obstacles as free.
    """
    x, y = map(float, position)
    row = math.floor((planner.height / 2 - y) / planner.resolution)
    col = math.floor((x + planner.width / 2) / planner.resolution)
    if 0 <= row < free.shape[0] and 0 <= col < free.shape[1] and free[row, col]:
        return row, col
    # At most three planning cells; never jump across a real wall or gap.
    radius = 3 * planner.resolution
    r0, r1 = max(0, row - 3), min(free.shape[0], row + 4)
    c0, c1 = max(0, col - 3), min(free.shape[1], col + 4)
    candidates = []
    for rr, cc in np.argwhere(free[r0:r1, c0:c1]):
        r, c = int(rr + r0), int(cc + c0)
        px, py = planner._world(r, c)
        d2 = (px - x)**2 + (py - y)**2
        if d2 <= radius**2:
            candidates.append((d2, r, c, px, py))
    for _, r, c, px, py in sorted(candidates):
        if blue_grid.continuous_segment_clear((x, y), (px, py), margin=11.5):
            return r, c
    return None


def maybe_build_local_plan(controller, frame, peer_states):
    """Build only this carrier's mission at its deployment deadline.

    Peer targets are provisional exclusions. An empty claimed-space attempt
    falls back on the next bounded retry to confirmed placements only.
    """
    c = controller
    if c._global_bomb_plan is not None:
        return c._global_bomb_plan
    step = int(frame.step)
    deadline = min(int(c._max_steps * DEPLOYMENT_SIM_FRACTION) + c._id * 4,
                   max(1, c._max_steps - 4))
    wall_due = (c._wall_limit is not None and
                frame.walltime >= DEPLOYMENT_WALL_FRACTION * c._wall_limit)
    if wall_due and not hasattr(c, '_local_wall_trigger_step'):
        c._local_wall_trigger_step = step
    wall_slot_due = (wall_due and
                    step >= c._local_wall_trigger_step + 4 * c._id)
    if step < deadline and not wall_slot_due:
        return None
    if not c.brain.ekf.initialized:
        return None
    raw = frame.inventory
    if not isinstance(raw, (int, np.integer)) or isinstance(raw, bool) or raw <= 0:
        return None
    cadence = max(150, c._plan_schedule.explore_interval)
    sec = c._plan_schedule.clock.sec_per_step()
    if sec is not None and sec > 0 and c._global_plan_last_cost_s > 0:
        cadence = max(cadence, math.ceil(c._global_plan_last_cost_s / (.05 * sec)))
    if getattr(c, '_local_origin_blocked', False):
        # No expensive build_plan ran: recheck the local map at navigation cadence.
        cadence = min(cadence, max(1, int(c.brain.config.get('replan_interval', 18))))
    if step - c._global_plan_check_step < cadence:
        return None
    c._global_plan_check_step = step
    started = time.perf_counter()
    nav = c._global_navigation_grid()
    positions = {c._id: tuple(map(float, c.brain.ekf.x[:2]))}
    if not all(math.isfinite(v) for v in positions[c._id]):
        return None
    planner = c._global_bomb_planner
    free = planner.walkable(nav)
    origin = _reachable_origin(planner, free, positions[c._id], c.brain.grid)
    c._local_origin_blocked = origin is None
    if origin is None:
        print('[red-local-plan] ' + json.dumps(dict(
            identifier=c._id, step=step, mode='local_deployment',
            reason='blocked_origin', primary_count=0, commit=False,
            known=round(c._global_known_fraction(nav), 4),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3))),
              flush=True)
        return None
    row, col = origin
    # Keep the measured pose unless the inflated grid required a nearby seed.
    x, y = positions[c._id]
    if (row != math.floor((planner.height / 2 - y) / planner.resolution)
            or col != math.floor((x + planner.width / 2) / planner.resolution)):
        positions[c._id] = planner._world(row, col)
    support = c._red_submission_support()
    support, _, _ = c.brain.red_map.mapper.suppress_disposal_support(support)
    if not np.any(support >= c.brain.red_map.support_threshold):
        print('[red-local-plan] ' + json.dumps(dict(
            identifier=c._id, step=step, mode='local_deployment',
            reason='no_observed_walls', primary_count=0, commit=False)), flush=True)
        return None
    placements = list(c._fleet_placements(peer_states))
    avoid_claims = not getattr(c, '_local_claim_retry', False)
    claims = (_claims(peer_states, c._id, step,
                      c._plan_book.plans.values(), placements,
                      c._global_bomb_planner.SITE_FULFILLED_TOLERANCE,
                      c._fleet_finish.done_mask)
              if avoid_claims else [])
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    reachable = labels == labels[row, col]
    planning_nav = np.asarray(nav).copy()
    planning_nav[free & ~reachable] = -1
    inventories = {i: (int(raw) if i == c._id else 0)
                   for i in range(c._team_size)}
    started = time.perf_counter()
    candidate = c._global_bomb_planner.build_plan(
        support, planning_nav, int(raw), step=step, source=c._id,
        epoch=c._global_bomb_epoch + 1, sun=c._sun_geometry(),
        disposal_bbox=c._disposal_planning_bbox(), inventories=inventories,
        placements=placements + claims, positions=positions,
        member_mask=1 << c._id, reserve_count=2, backup_owners=[c._id])
    c._global_plan_last_cost_s = time.perf_counter() - started
    viable = c._plan_schedule.viable(candidate)
    # Do not let provisional peer claims permanently exhaust observed space.
    c._local_claim_retry = bool(claims and not viable)
    decision = dict(
        identifier=c._id, step=step, mode='local_deployment',
        reason='wall_budget' if wall_due and step < deadline else 'deployment_step',
        primary_count=candidate.get('primary_count', 0), commit=viable,
        known=round(c._global_known_fraction(nav), 4),
        fusion_sources=len(c.brain.red_map.fusion.summary().get('sources', ())),
        plan_ms=round(c._global_plan_last_cost_s * 1000, 1),
        provisional_claims=len(claims), deadline=deadline)
    c._global_plan_snapshot_info = decision
    print('[red-local-plan] ' + json.dumps(decision), flush=True)
    if not viable:
        return None
    if any(record[4] != c._id for record in candidate['sites']):
        raise ValueError('Independent deployment cannot assign another carrier')
    c._global_bomb_epoch += 1
    c._global_bomb_plan = candidate
    c._plan_book.receive([candidate], c._global_bomb_planner, c._plan_schedule.viable)
    c._global_bomb_task = None
    c._replacement = None
    c._plan_created_step = step
    c.brain.thickwall_probe = False
    return candidate
