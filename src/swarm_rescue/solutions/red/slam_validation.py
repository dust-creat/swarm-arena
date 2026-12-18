# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Bounded independent sensor checks for candidate historical map poses.

Non-keyframe scans are held out from graph factors. The test evaluates geometric
consistency, not simulator accuracy; a common rigid displacement is unobservable.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .lidar_localization import LidarOdometryLocalizer
from .pose_graph import compose, transform_points


@dataclass(frozen=True)
class ValidationSettings:
    max_training: int = 48
    max_validation: int = 12
    max_points: int = 150
    temporal_gap: int = 6
    min_scans: int = 3
    min_overlap: float = .35
    improvement_px: float = .15
    improvement_fraction: float = .03


def _sample(items, maximum):
    if len(items) <= maximum:
        return items
    return [items[i] for i in np.linspace(0, len(items)-1, maximum, dtype=int)]


def _split(records, keyframe_steps, settings):
    keyframe_steps = set(keyframe_steps)
    eligible = [i for i, r in enumerate(records) if r.observation.t not in keyframe_steps]
    held = set(eligible[4::5])
    validation = _sample(sorted(held), settings.max_validation)
    training = _sample([i for i in range(len(records)) if i not in held], settings.max_training)
    return training, validation


def validate_scans(records, old_poses, new_poses, keyframe_steps, settings=None):
    """Require held-out endpoint improvement without worse free-ray conflicts.

    All reserved scans are excluded from reference geometry, even those omitted
    by the bounded validation sample. References also exclude temporal neighbors
    <= temporal_gap and the same anchor (which would move rigidly with the
    holdout). Only filtered static lidar endpoints provide wall evidence.
    """
    cfg = settings or ValidationSettings()
    metrics = {}
    def result(accepted, reason):
        return dict(accepted=accepted, reason=reason, metrics=metrics)
    if not records:
        return result(False, 'insufficient_validation')
    training, validation = _split(records, keyframe_steps, cfg)
    metrics.update(training_scans=len(training), reserved_scans=len(validation),
                   validation_steps=[int(records[i].observation.t) for i in validation])
    if len(validation) < cfg.min_scans or not training:
        return result(False, 'insufficient_validation')
    clouds = {}
    worlds = [{}, {}]
    origins = [{}, {}]
    try:
        for i in set(training+validation):
            record = records[i]
            points, valid = LidarOdometryLocalizer._wall_scan(record.observation)
            if points is None or np.count_nonzero(valid) < 25:
                continue
            points = points[valid]
            points = points[np.linspace(0, len(points)-1, min(cfg.max_points, len(points)), dtype=int)]
            clouds[i] = points
            for k, poses in enumerate((old_poses, new_poses)):
                pose = compose(poses[record.node_id], record.local_pose)
                if not np.isfinite(pose).all():
                    return result(False, 'invalid_validation_pose')
                worlds[k][i] = transform_points(points, pose)
                origins[k][i] = pose[:2]
    except (ValueError, IndexError, TypeError):
        return result(False, 'invalid_validation_pose')
    errors = [[], []]
    conflicts = [[], []]
    scan_errors = [[], []]
    used_steps = []
    for i in validation:
        if i not in clouds:
            continue
        refs = [j for j in training if j in clouds and
                records[j].node_id != records[i].node_id and
                abs(records[j].observation.t-records[i].observation.t) > cfg.temporal_gap]
        if not refs:
            continue
        distances, free_rates = [], []
        for k in (0, 1):
            tree = cKDTree(np.concatenate([worlds[k][j] for j in refs]))
            hits = worlds[k][i]
            distances.append(tree.query(hits)[0])
            rays = hits-origins[k][i]
            lengths = np.linalg.norm(rays, axis=1)
            # Use strictly interior free samples, outside the 14px hit margin.
            fractions = np.minimum(np.array([.3, .6, .85])[None, :],
                                   np.maximum(0., 1.-14./lengths[:, None]))
            free = origins[k][i]+rays[:, None, :]*fractions[:, :, None]
            free_rates.append(tree.query(free.reshape(-1, 2))[0] < 3.)
        # Ignore regions unseen by both alternatives; loss of overlap from an
        # initially supported scan is retained and cannot evade the comparison.
        if max(np.mean(distances[0] < 12.), np.mean(distances[1] < 12.)) < cfg.min_overlap:
            continue
        used_steps.append(int(records[i].observation.t))
        for k in (0, 1):
            capped = np.minimum(distances[k], 20.)
            scan_errors[k].append(float(np.mean(capped)))
            errors[k].extend(capped.tolist())
            conflicts[k].extend(free_rates[k].tolist())
    metrics.update(validation_scans=len(used_steps), used_steps=used_steps)
    if len(used_steps) < cfg.min_scans:
        return result(False, 'insufficient_overlap')
    before, after = [float(np.mean(v)) for v in errors]
    free_before, free_after = [float(np.mean(v)) for v in conflicts]
    metrics.update(endpoint_before_px=before, endpoint_after_px=after,
                   endpoint_improvement_px=before-after,
                   free_conflict_before=free_before, free_conflict_after=free_after,
                   worsened_scans=int(np.count_nonzero(np.array(scan_errors[1]) > np.array(scan_errors[0])+1.5)))
    if free_after > free_before+.01:
        return result(False, 'free_ray_conflicts')
    if after > before+.1:
        return result(False, 'endpoint_worsened')
    if metrics['worsened_scans'] > len(used_steps)//3:
        return result(False, 'historical_scans_worsened')
    if before-after < max(cfg.improvement_px, cfg.improvement_fraction*before):
        return result(False, 'no_independent_improvement')
    return result(True, 'independent_improvement')
