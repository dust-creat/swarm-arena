# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Offline route metrics on observed navigation masks, never map truth."""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt


def route_metrics(path, blocked, unknown, cell_size):
    """Clearance is to blocked cell centres, not hull-to-physical-wall gap."""
    cells = np.asarray(path, dtype=int).reshape(-1, 2)
    if not len(cells):
        return None
    steps = np.diff(cells, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    angles = []
    for a, b in zip(steps, steps[1:]):
        cosine = np.clip(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.)
        angles.append(math.acos(float(cosine)))
    unknown_steps = int(np.count_nonzero(unknown[tuple(cells[1:].T)]))
    clearance = (distance_transform_edt(~blocked)[tuple(cells.T)] * cell_size
                 if np.any(blocked) else None)
    return dict(length_px=float(lengths.sum()*cell_size),
                weighted_cost=float(lengths.sum()+.4*unknown_steps),
                unknown_steps=unknown_steps,
                turns=sum(angle > 1.e-7 for angle in angles),
                turn_radians=float(sum(angles)),
                blocked_centre_clearance_min_px=(float(clearance.min()) if clearance is not None else None),
                blocked_centre_clearance_mean_px=(float(clearance.mean()) if clearance is not None else None))


def observed_goal_segments(records):
    """Observed query-to-query motion only; no inferred arrival or flight time."""
    segments = []
    current = []
    for record in records:
        if current and record['goal'] != current[-1]['goal']:
            segments.append(current)
            current = []
        current.append(record)
    if current:
        segments.append(current)
    result = []
    for group in segments:
        stamped = [r for r in group if type(r.get('step')) is int]
        if len(stamped) < 2:
            continue
        result.append(dict(identifier=group[0]['identifier'],
            goal=list(group[0]['goal']), queries=len(group),
            observed_elapsed_steps=stamped[-1]['step']-stamped[0]['step'],
            observed_estimated_motion_px=sum(math.dist(a['start_world'], b['start_world'])
                for a, b in zip(stamped, stamped[1:])),
            start_target_distance_px=math.dist(stamped[0]['start_world'], stamped[0]['goal_world']),
            end_target_distance_px=math.dist(stamped[-1]['start_world'], stamped[-1]['goal_world'])))
    return result
