# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Progress measured from estimated poses and executable local-map routes."""
from collections import Counter, deque
import math

import numpy as np


def remaining_distance(position, path):
    """Project onto the nearby route prefix, retaining the remaining detour."""
    points = np.asarray(path, dtype=float)
    p = np.asarray(position, dtype=float)
    if not len(points):
        return None
    if len(points) == 1:
        return float(np.linalg.norm(p-points[0]))
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    tails = np.r_[np.cumsum(lengths[::-1])[::-1], 0.]
    choices = []
    for i in range(min(12, len(lengths))):
        delta = points[i+1]-points[i]
        ratio = float(np.clip(np.dot(p-points[i], delta)/max(1.e-9, lengths[i]**2), 0., 1.))
        gap = float(np.linalg.norm(p-(points[i]+ratio*delta)))
        choices.append((gap, gap+(1-ratio)*lengths[i]+tails[i+1]))
    return float(min(choices)[1])


class TaskProgress:
    """Allow detours; detect repeated circuits and long unproductive missions."""
    def __init__(self, key, step, position):
        self.key, self.started = key, int(step)
        self.last_motion = self.last_progress = self.last_best = int(step)
        self.anchor = np.asarray(position, dtype=float).copy()
        self.best = math.inf
        self.initial = None
        self.route_at = None
        self.previous = None
        self.history = deque(maxlen=160)
        self.last_sample = -1000
        self.recoveries = 0

    def observe(self, step, position, remaining=None, route_at=None):
        p = np.asarray(position, dtype=float)
        if np.linalg.norm(p-self.anchor) >= 6.:
            self.anchor = p.copy()
            self.last_motion = step
        if remaining is not None and math.isfinite(remaining):
            if self.initial is None:
                self.initial = remaining
            if self.route_at != route_at or self.previous is None:
                # Changing routes invalidates the previous distance baseline.
                # A route change by itself is not evidence of flight progress.
                self.best = self.previous = remaining
                # Reset comparability, not evidence of progress. A new path
                # can be produced while the agent has been motionless.
            else:
                if remaining < self.best - 6.:
                    self.best, self.last_best = remaining, step
                if remaining < self.previous - 6.:
                    self.last_progress = step
                    self.previous = remaining
            self.route_at = route_at
        if step-self.last_sample >= 6:
            cell = tuple(np.floor(p/25.).astype(int))
            if not self.history or self.history[-1] != cell:
                self.history.append(cell)
            self.last_sample = step

    def failure(self, step, speed=2.464792):
        age = step-self.started
        if age >= 120 and step-self.last_progress >= 90:
            recent = list(self.history)[-80:]
            counts = Counter(recent)
            if len(recent) >= 12 and sum(n-1 for n in counts.values()) >= 6:
                return 'repeated_route'
        allowance = max(240., min(900., 3.*(self.initial or 300.)/speed+90.))
        if age > allowance:
            return 'task_timeout'
        if step-max(self.last_motion, self.last_progress, self.last_best) >= 45:
            return 'no_progress'
        return None


def route_steps(distance, speed=2.464792, reserve=20.):
    return max(0., float(distance)-32.)/speed+reserve
