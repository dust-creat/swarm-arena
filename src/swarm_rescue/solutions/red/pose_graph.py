# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Bounded SE(2) graph; sensor constraints only, no simulator interfaces."""
from dataclasses import dataclass
import math
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def wrap(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


def _pose(value):
    value = np.asarray(value, dtype=float).copy()
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Expected finite SE(2) pose')
    value[2] = wrap(value[2])
    return value


def transform_points(points, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.asarray(points) @ np.array([[c, s], [-s, c]]) + pose[:2]


def compose(a, b):
    return np.r_[transform_points(np.asarray(b[:2])[None], a)[0], wrap(a[2]+b[2])]


def inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c*a[0]-s*a[1], s*a[0]-c*a[1], wrap(-a[2])])


def between(a, b):
    return compose(inverse(a), b)


def _sqrt_information(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (3, 3) or not np.isfinite(value).all()
            or not np.allclose(value, value.T, atol=1.e-9)):
        raise ValueError('Expected symmetric finite information')
    try:
        return np.linalg.cholesky(value).T
    except np.linalg.LinAlgError as exc:
        raise ValueError('Information must be positive definite') from exc


@dataclass
class Constraint:
    i: int
    j: int | None
    measurement: np.ndarray
    sqrt_information: np.ndarray
    kind: str


class PoseGraph:
    def __init__(self, max_nodes=160):
        if max_nodes < 2:
            raise ValueError('At least two nodes required')
        self.max_nodes = int(max_nodes)
        self.poses = []
        self.edges = []
        self.stats = dict(optimizations=0, accepted=0, rejected=0, seconds=0.)

    def add_node(self, pose):
        if len(self.poses) >= self.max_nodes:
            raise ValueError('Pose graph capacity reached')
        self.poses.append(_pose(pose))
        return len(self.poses)-1

    def _node(self, i):
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.poses):
            raise ValueError('Unknown graph node')

    def add_edge(self, i, j, measurement, information, kind='odometry'):
        """Information is for Log-like error between measurement and prediction.

        Translation residuals live in the measurement's child orientation,
        not the world frame; callers must rotate anisotropic covariances.
        """
        self._node(i)
        self._node(j)
        if i == j:
            raise ValueError('Self edge is not a constraint')
        self.edges.append(Constraint(int(i), int(j), _pose(measurement),
                                     _sqrt_information(information), str(kind)))
        return True

    def add_prior(self, i, measurement, information):
        self._node(i)
        self.edges.append(Constraint(int(i), None, _pose(measurement),
                                     _sqrt_information(information), 'prior'))
        return True

    def remove_edge(self, index):
        del self.edges[index]

    def optimize(self, max_nfev=20):
        started = time.perf_counter()
        self.stats['optimizations'] += 1
        result = dict(accepted=False, cost_before=0., cost_after=0.,
                      max_translation=0., max_rotation=0.)
        if len(self.poses) < 2 or not self.edges:
            return result
        old = np.asarray(self.poses).copy()
        sparsity = lil_matrix((3*len(self.edges), 3*(len(old)-1)), dtype=int)
        for k, edge in enumerate(self.edges):
            for i in (edge.i, edge.j):
                if i is not None and i > 0:
                    sparsity[3*k:3*k+3, 3*(i-1):3*i] = 1

        def residual(flat):
            poses = np.vstack((old[0], flat.reshape(-1, 3)))
            values = []
            for edge in self.edges:
                prediction = (poses[edge.i] if edge.j is None else
                              between(poses[edge.i], poses[edge.j]))
                error = between(edge.measurement, prediction)
                values.extend(edge.sqrt_information @ error)
            return np.asarray(values)

        def objective(r):
            a = np.abs(r)
            return float(np.sum(np.where(a <= 2., .5*r*r, 2.*a-2.)))

        flat = old[1:].ravel()
        result['cost_before'] = objective(residual(flat))
        try:
            fit = least_squares(residual, flat, jac_sparsity=sparsity.tocsr(),
                                loss='huber', f_scale=2., max_nfev=max(1, int(max_nfev)),
                                x_scale='jac', ftol=1.e-5, xtol=1.e-5, gtol=1.e-5)
            proposed = np.vstack((old[0], fit.x.reshape(-1, 3)))
            proposed[:, 2] = wrap(proposed[:, 2])
            result['cost_after'] = objective(residual(proposed[1:].ravel()))
            result['max_translation'] = float(np.linalg.norm(proposed[:, :2]-old[:, :2], axis=1).max())
            result['max_rotation'] = float(np.abs(wrap(proposed[:, 2]-old[:, 2])).max())
            if (np.isfinite(proposed).all() and np.isfinite(result['cost_after'])
                    and result['cost_after'] <= result['cost_before']+1.e-8
                    and result['max_translation'] <= 150.
                    and result['max_rotation'] <= math.radians(25.)):
                self.poses[:] = [p.copy() for p in proposed]
                result['accepted'] = True
        except (ValueError, np.linalg.LinAlgError):
            result['cost_after'] = math.inf
        self.stats['accepted' if result['accepted'] else 'rejected'] += 1
        self.stats['seconds'] += time.perf_counter()-started
        return result
