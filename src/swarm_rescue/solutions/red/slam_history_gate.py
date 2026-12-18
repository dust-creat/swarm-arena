# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Protect all local history, including distant returns, before map revision."""
import numpy as np

from .pose_graph import between, transform_points, wrap


def validate_history(old_poses, new_poses, keyframes):
    result = dict(accepted=True, reason='history_bounded', max_translation=0.,
                  requires_strong_validation=False,
                  max_rotation=0., max_endpoint_p95=0., max_relative_translation=0.,
                  max_relative_rotation=0.)
    previous = None
    for frame in keyframes:
        a, b = np.asarray(old_poses[frame.node]), np.asarray(new_poses[frame.node])
        if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(frame.cloud).all():
            result.update(accepted=False, reason='invalid_history')
            return result
        delta = between(a, b)
        result['max_translation'] = max(result['max_translation'], float(np.linalg.norm(delta[:2])))
        result['max_rotation'] = max(result['max_rotation'], abs(float(delta[2])))
        if len(frame.cloud):
            motion = np.linalg.norm(transform_points(frame.cloud, b)-transform_points(frame.cloud, a), axis=1)
            result['max_endpoint_p95'] = max(result['max_endpoint_p95'], float(np.percentile(motion, 95)))
        if previous is not None:
            old_relative = between(old_poses[previous.node], a)
            new_relative = between(new_poses[previous.node], b)
            error = between(old_relative, new_relative)
            result['max_relative_translation'] = max(result['max_relative_translation'], float(np.linalg.norm(error[:2])))
            result['max_relative_rotation'] = max(result['max_relative_rotation'], abs(float(wrap(error[2]))))
        previous = frame
    result['requires_strong_validation'] = (
        result['max_translation'] > 12. or result['max_rotation'] > .05
        or result['max_endpoint_p95'] > 15.
        or result['max_relative_translation'] > 10.
        or result['max_relative_rotation'] > .04)
    # Moderate corrections proceed to independent sensor validation. Only gross
    # deformation is vetoed by magnitude alone; previous limits are warnings.
    if (not all(np.isfinite(v) for v in result.values() if isinstance(v, float))
            or result['max_translation'] > 60. or result['max_rotation'] > .35
            or result['max_endpoint_p95'] > 75.
            or result['max_relative_translation'] > 50.
            or result['max_relative_rotation'] > .35):
        result.update(accepted=False, reason='historical_deformation')
    elif result['requires_strong_validation']:
        result['reason'] = 'history_requires_evidence'
    return result
