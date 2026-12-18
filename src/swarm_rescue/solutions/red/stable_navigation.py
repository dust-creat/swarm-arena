# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""D* Lite stable-goal navigation with an explicit JPS-X override."""
import os
import time

import numpy as np


def stable_path(grid, start, goal, limit=5000, approach=True):
    mode = os.environ.get('SWARM_RED_STABLE_PLANNER', 'dstar')
    recording = os.environ.get('SWARM_RED_ROUTE_TRACE', '')
    if mode != 'dstar' and not recording:
        avoid = execution_exclusions(grid)
        return fallback_path(grid, start, goal, limit, approach, avoid)
    trial = getattr(grid, '_stable_trial', None)
    if trial is None:
        trial = grid._stable_trial = StableTrial(grid, mode, recording)
    return trial.plan(start, goal, limit, approach)


def execution_exclusions(grid):
    step = getattr(grid, '_stable_trial_step', 0)
    active = [item for item in getattr(grid, '_execution_avoid', ()) if item[2] > step]
    grid._execution_avoid = active
    return [(point, radius) for point, radius, _ in active]


def fallback_path(grid, start, goal, limit, approach, avoid):
    path = grid.astar(start, goal, limit=limit, approach=approach, avoid=avoid)
    if (avoid and approach and grid.last_astar_status != 'limit' and
            (not path or np.linalg.norm(np.asarray(path[-1])-goal) > 32.)):
        # A failed temporary detour is not evidence the measured map is
        # disconnected. Retry its original geometry before retiring a site.
        grid._execution_avoid = []
        path = grid.astar(start, goal, limit=limit, approach=approach)
    return path


class StableTrial:
    def __init__(self, grid, mode, recording):
        self.grid, self.mode = grid, mode
        self.planner = None
        self.stream = None
        self.identifier = getattr(grid, '_stable_trial_identifier', None)
        self.stats = dict(calls=0, seconds=0., max_seconds=0., dstar_calls=0,
                          fallbacks=0, unsupported=0)
        grid.stable_planning_stats = self.stats
        if recording:
            import gzip
            import tempfile
            from pathlib import Path
            Path(recording).mkdir(parents=True, exist_ok=True)
            descriptor, path = tempfile.mkstemp(prefix='stable_', suffix='.pkl.gz',
                                               dir=recording)
            os.close(descriptor)
            self.stream = gzip.open(path, 'wb', compresslevel=1)
            import atexit
            atexit.register(self.stream.close)
        if mode == 'dstar':
            from .dstar_lite import DStarLite
            self.planner = DStarLite(grid.shape)

    def plan(self, start, goal, limit, approach):
        grid = self.grid
        started = time.perf_counter()
        blocked = grid.blocked(False)
        blocked |= grid.disposal_mask()
        avoid = execution_exclusions(grid)
        blocked |= grid.avoid_mask(np.asarray(start), avoid)
        a, b = grid.index(start), grid.index(goal)
        blocked[a] = False  # Same start permission as JPS-X.
        unknown = grid.seen == 0
        eligible = not blocked[b]
        used = 'jps'
        grid.last_dstar_status = None
        grid.last_fallback_status = None
        if self.planner is not None and eligible:
            self.stats['dstar_calls'] += 1
            cells, status = self.planner.plan(blocked, unknown, a, b, limit=limit)
            grid.last_dstar_status = status
            if status == 'reached':
                path = [grid.point(cell) for cell in cells]
                grid.last_astar_status, grid.last_refined = status, False
                grid.last_narrow = False
                used = 'dstar'
            else:
                self.stats['fallbacks'] += 1
                path = fallback_path(grid, start, goal, limit, approach, avoid)
                grid.last_fallback_status = grid.last_astar_status
                if status == 'limit' and grid.last_fallback_status != 'reached':
                    # Incomplete search is not a proof of disconnection.
                    grid.last_astar_status = 'limit'
        else:
            if self.planner is not None:
                self.stats['unsupported'] += 1
                self.stats['fallbacks'] += 1
            path = fallback_path(grid, start, goal, limit, approach, avoid)
            grid.last_fallback_status = grid.last_astar_status
        elapsed = time.perf_counter() - started
        self.stats['calls'] += 1
        self.stats['seconds'] += elapsed
        self.stats['max_seconds'] = max(self.stats['max_seconds'], elapsed)
        if self.stream:
            import pickle
            if avoid and not execution_exclusions(grid):
                blocked = grid.blocked(False) | grid.disposal_mask()
                blocked[a] = False
                eligible = not blocked[b]
            record = dict(identifier=self.identifier, step=getattr(grid, '_stable_trial_step', None),
                shape=grid.shape, size=grid.size.copy(), cell=grid.cell,
                blocked=np.packbits(blocked), unknown=np.packbits(unknown),
                start=a, goal=b, start_world=np.asarray(start).copy(),
                goal_world=np.asarray(goal).copy(), eligible=eligible,
                path=[tuple(grid.index(p)) for p in path],
                status=grid.last_astar_status, refined=grid.last_refined,
                used=used, seconds=elapsed, stats=dict(self.stats))
            pickle.dump(record, self.stream, protocol=5)
            self.stream.flush()
        return path
