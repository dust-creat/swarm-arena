# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Robust *relative* Lidar registration, independent of Manhattan-world axes.

No simulator geometry is accessed. The reference is the preceding accepted scan
in the drone's own local frame. We estimate observable SE(2) increments with
point-to-line ICP, using trimmed/Huber residuals and degeneracy checks. This
is a short-term odometry measurement, NOT an absolute position fix.
"""
from __future__ import annotations

import math
import numpy as np


def _rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.column_stack((c*points[:, 0]-s*points[:, 1],
                            s*points[:, 0]+c*points[:, 1]))


class RelativeScanMatcher:
    """Register consecutive scans with a genuine observability test.

    A single infinite straight wall cannot determine along-wall translation.
    In that case only the observable yaw and wall-normal motion are eligible.
    """

    def __init__(self):
        self.reference = None        # points and normals in previous body frame
        self.reference_pose = None   # previous estimated world pose
        self.accepted = 0
        self.rejected = 0
        self.last_inliers = 0
        self.last_yaw_information = 0.
        self.last_reason = 'uninitialized'
        self.reference_updated = False
        self.last_delta_yaw = 0.

    @staticmethod
    def _surface(points, valid):
        """Estimate local normals only on genuine contiguous ray surfaces."""
        idx = np.arange(4, len(points)-4, 2)
        a, m, b = points[idx-3], points[idx], points[idx+3]
        segment = b-a
        span = np.linalg.norm(segment, axis=1)
        mid_offset = m-a
        residual = np.abs(segment[:, 0]*mid_offset[:, 1]
                          -segment[:, 1]*mid_offset[:, 0])/np.maximum(span, 1.)
        valid_idx = (valid[idx-3] & valid[idx] & valid[idx+3]
                     & (span > 6.) & (span < 85.) & (residual < 4.5))
        tangent = segment/np.maximum(span[:, None], 1.)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        return m[valid_idx], normal[valid_idx]

    def observe(self, points, valid, world_pose, *, allow_correction=True):
        """Return (delta_body[2], delta_yaw, yaw_variance) or None.

        Delta is measured from the *odometry predicted* relative transformation,
        not relative to an absolute map. Only yaw is fused: point-to-line scan
        registration estimates translation internally so that heading is not
        contaminated by odometry's noisy displacement direction. Translation
        must be handled by a separately observable map/landmark measurement.
        """
        if points is None or valid is None or len(points) < 25:
            self.last_reason = 'no_scan'
            return None
        pose = np.asarray(world_pose, float).copy()
        self.reference_updated = False
        reference_points, reference_normals = self._surface(points, valid)
        current = np.asarray(points[valid][::2], float)
        # Update reference *after* matching to avoid matching a scan with itself.
        previous, previous_pose = self.reference, self.reference_pose
        # High-confidence surfaces are used as the next reference even if the
        # current scan is not yet good enough to be registered.
        if len(reference_points) >= 16:
            self.reference = (reference_points, reference_normals)
            self.reference_pose = pose
            self.reference_updated = True
        if previous is None or previous_pose is None:
            self.last_reason = 'no_reference'
            return None
        if not allow_correction:
            self.last_reason = 'gps_available'
            return None
        fixed, normals = previous
        if len(fixed) < 16 or len(current) < 20:
            self.last_reason = 'not_enough_returns'
            return None
        # Express odometry-predicted displacement in the reference scan frame.
        translation = _rotate((pose[:2]-previous_pose[:2])[None, :], -previous_pose[2])[0]
        yaw = (pose[2]-previous_pose[2]+math.pi)%(2*math.pi)-math.pi
        # Short-baseline registration deliberately rejects any untracked jump.
        if np.linalg.norm(translation) > 52 or abs(yaw) > .35:
            self.last_reason = 'baseline_too_long'
            return None
        correction = np.zeros(3)
        had_solution = False
        for it in range(4):
            transformed = _rotate(current, yaw+correction[2])+translation+correction[:2]
            # Small 91x~75 matrix; avoids adding scipy as competition dependency.
            distances2 = np.sum((transformed[:, None, :]-fixed[None, :, :])**2, axis=2)
            nearest = np.argmin(distances2, axis=1)
            euclidean = np.sqrt(distances2[np.arange(len(current)), nearest])
            matched_normal = normals[nearest]
            signed = np.sum((transformed-fixed[nearest])*matched_normal, axis=1)
            mask = (euclidean < 13.) & (np.abs(signed) < 7.)
            if np.count_nonzero(mask) < 19:
                self.last_reason = 'few_matches'
                self.rejected += 1
                return None
            n = matched_normal[mask]
            rot_p = _rotate(current[mask], yaw+correction[2])
            yaw_jac = n[:, 0]*(-rot_p[:, 1])+n[:, 1]*rot_p[:, 0]
            J = np.column_stack((n, yaw_jac))
            err = signed[mask]
            # Robust M-estimator: reduce the impact of moving objects, corners,
            # and small mismatches without treating them as global landmarks.
            weights = np.minimum(1., 2.5/np.maximum(np.abs(err), 1.e-6))
            A = J * weights[:, None]
            H = J.T@A
            b = J.T@(weights*err)
            # A weak damping prior avoids singular normal equations. We never
            # claim that this prior makes a geometrically invisible axis known.
            H += np.diag([.05, .05, 25.])
            try:
                delta = np.linalg.solve(H, -b)
            except np.linalg.LinAlgError:
                self.last_reason = 'singular'
                return None
            if np.linalg.norm(delta[:2]) > 6. or abs(delta[2]) > .095:
                self.last_reason = 'large_update'
                self.rejected += 1
                return None
            correction += delta
            had_solution = True
            if np.linalg.norm(delta[:2]) < .15 and abs(delta[2]) < .001:
                break
        if not had_solution:
            return None
        # Reassociate once at the optimized pose, for a fair acceptance check.
        transformed = _rotate(current, yaw+correction[2])+translation+correction[:2]
        distances2 = np.sum((transformed[:, None, :]-fixed[None, :, :])**2, axis=2)
        nearest = np.argmin(distances2, axis=1)
        euclidean = np.sqrt(distances2[np.arange(len(current)), nearest])
        normals_now = normals[nearest]
        signed = np.sum((transformed-fixed[nearest])*normals_now, axis=1)
        good = (euclidean < 11.) & (np.abs(signed) < 5.)
        self.last_inliers = int(np.count_nonzero(good))
        if self.last_inliers < max(23, int(.33*len(current))):
            self.last_reason = 'poor_overlap'
            self.rejected += 1
            return None
        median_error = float(np.median(np.abs(signed[good])))
        if median_error > 3.5 or abs(correction[2]) > .12:
            self.last_reason = 'high_residual'
            self.rejected += 1
            return None
        n = normals_now[good]
        rot_p = _rotate(current[good], yaw+correction[2])
        yaw_jac = n[:, 0]*(-rot_p[:, 1])+n[:, 1]*rot_p[:, 0]
        J = np.column_stack((n, yaw_jac))
        weights = np.minimum(1., 2.5/np.maximum(np.abs(signed[good]), 1.e-6))
        H = (J.T*weights)@J
        # Schur complement: yaw information left after translation has been
        # freely adjusted. This rejects degenerate/no-feature geometry.
        Hxy = H[:2, :2]
        h = H[:2, 2]
        yaw_information = max(0., float(H[2, 2]-h@np.linalg.pinv(Hxy, rcond=1.e-5)@h))
        self.last_yaw_information = yaw_information
        if yaw_information < 1800.:
            self.last_reason = 'yaw_unobservable'
            return None
        # Independent beam count is much less than ray count because points
        # on a wall are correlated. Keep a conservative multi-degree variance.
        var = max(math.radians(1.4)**2, min(math.radians(5.)**2,
                                            (2.5**2/yaw_information)*8.))
        self.accepted += 1
        self.last_delta_yaw = float(correction[2])
        self.last_reason = 'accepted'
        return correction[:2], float(correction[2]), float(var)
