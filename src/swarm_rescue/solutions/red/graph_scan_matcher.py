# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Full-rank robust point-to-line registration for graph constraints."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial import cKDTree
from .pose_graph import transform_points, wrap


@dataclass(frozen=True)
class ScanMatch:
    transform: np.ndarray
    covariance: np.ndarray
    inliers: int
    rmse: float
    overlap: float


class GraphScanMatcher:
    def __init__(self, max_iterations=12, max_distance=18., min_overlap=.45):
        self.max_iterations = int(max_iterations)
        self.max_distance = float(max_distance)
        self.min_overlap = float(min_overlap)
        self.last_reason = 'uninitialized'

    def match(self, reference_points, current_points, initial):
        self.last_reason = 'invalid_scan'
        fixed, moving = np.asarray(reference_points, float), np.asarray(current_points, float)
        pose = np.asarray(initial, float).copy()
        if (fixed.ndim != 2 or moving.ndim != 2 or fixed.shape[1:] != (2,)
                or moving.shape[1:] != (2,) or pose.shape != (3,)
                or min(len(fixed), len(moving)) < 30 or not np.isfinite(fixed).all()
                or not np.isfinite(moving).all() or not np.isfinite(pose).all()):
            return None
        # Bound association work independent of caller history size.
        fixed = fixed[::max(1, math.ceil(len(fixed)/600))]
        moving = moving[::max(1, math.ceil(len(moving)/300))]
        tree = cKDTree(fixed)
        distances, neighbors = tree.query(fixed, k=7)
        patches = fixed[neighbors]
        centered = patches-patches.mean(axis=1, keepdims=True)
        eigen, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', centered, centered)/7.)
        normals = vectors[:, :, 0]
        surfaces = ((eigen[:, 0] < .12*np.maximum(eigen[:, 1], 1.e-6))
                    & (eigen[:, 1] > 1.) & (distances[:, -1] < 45.))
        initial = pose.copy()
        radius = max(30., float(np.median(np.linalg.norm(moving, axis=1))))

        def associate(x):
            rotated = transform_points(moving, [0., 0., x[2]])
            transformed = rotated+x[:2]
            distances, ids = tree.query(transformed)
            n = normals[ids]
            err = np.sum((transformed-fixed[ids])*n, axis=1)
            good = surfaces[ids] & (distances < self.max_distance) & (np.abs(err) < 10.)
            J = np.column_stack((n, -n[:, 0]*rotated[:, 1]+n[:, 1]*rotated[:, 0]))
            return err[good], J[good], ids[good]

        for _ in range(self.max_iterations):
            error, J, ids = associate(pose)
            if len(error) < 25:
                self.last_reason = 'few_matches'
                return None
            weights = np.minimum(1., 2.5/np.maximum(np.abs(error), 1.e-9))
            scaled = J/np.array([1., 1., radius])
            H = (scaled.T*weights) @ scaled
            spectrum = np.linalg.eigvalsh(H)
            if spectrum[0] < 1. or spectrum[0]/max(spectrum[-1], 1.e-9) < .015:
                self.last_reason = 'degenerate'
                return None
            delta = np.linalg.solve(H, -(scaled.T@(weights*error))) / np.array([1., 1., radius])
            if np.linalg.norm(delta[:2]) > 15. or abs(delta[2]) > .12:
                self.last_reason = 'large_update'
                return None
            pose += delta
            pose[2] = wrap(pose[2])
            if np.linalg.norm(delta[:2]) < .03 and abs(delta[2]) < .0003:
                break
        error, J, ids = associate(pose)
        overlap = len(np.unique(ids))/max(1, min(len(moving), len(fixed)))
        rmse = float(np.sqrt(np.mean(error**2))) if len(error) else math.inf
        if (len(error) < 25 or overlap < self.min_overlap or rmse > 3.5
                or np.linalg.norm(pose[:2]-initial[:2]) > 45.
                or abs(wrap(pose[2]-initial[2])) > .25):
            self.last_reason = 'poor_fit'
            return None
        H = J.T@J
        scaled = J/np.array([1., 1., radius])
        spectrum = np.linalg.eigvalsh(scaled.T@scaled)
        if spectrum[0] < 1. or spectrum[0]/max(spectrum[-1], 1.e-9) < .015:
            self.last_reason = 'degenerate'
            return None
        covariance = np.linalg.inv(H)*max(1., rmse**2)*8.
        covariance += np.diag([2.**2, 2.**2, math.radians(1.)**2])
        # Graph residual translation is R(z)^T (t_pred - t_z).
        # Transport additive ICP covariance into that residual frame.
        c, s = np.cos(pose[2]), np.sin(pose[2])
        transport = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        covariance = transport@covariance@transport.T
        self.last_reason = 'accepted'
        return ScanMatch(pose.copy(), covariance, len(error), rmse, float(overlap))
