# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Opposite-side crossing schedule for red place-mode exploration.

Nonzero-ID drones explore the ring outside drone 0's centred rectangle.  Until the
fleet has a bomb plan, the only way to hand map tiles to drone 0 (and later to
pick the plan up from it) is to pass inside its official radio range.  Before the forced-plan step, a crossing flies through the middle to the
opposite side. From that step onward, its goal is the nearest navigable point
to the map centre in its reachable component, so the radio link can deliver
the newly generated bomb plan.

Before the forced step, the trigger probability is a normalised logistic
anchored on the two plan schedule steps (window opens / forced plan).
Once the deadline arrives, unassigned drones persist at their centre rendezvous
until they receive a bomb task, which immediately preempts the rendezvous:

    p(t0) = 0.00   t0 = plan window opens
    p(tm) = 0.25   tm = midpoint of [t0, t1]
    p(t1) = 0.50   t1 = forced plan step
    p(t)  = 0.50   for t > t1  (legacy schedule value; rendezvous is mandatory)

The trigger uses only the simulation step. Goal selection uses the same local
navigation grid as the controller, not simulator ground truth.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from swarm_rescue.simulation.utils.constants import RANGE_COMMUNICATION

# Logistic steepness in units of "the window half-width": 8 means the sigmoid
# argument spans roughly [-4, +4] across [t0, t1], which keeps the middle of
# the window close to linear while the ends flatten out.
LOGISTIC_STEEP = 16.0


def _sigmoid(value):
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class CrossingSchedule:
    """Step-indexed crossing probability with three fixed anchors."""

    def __init__(self, start_step, forced_step, assembly_step=None):
        start = int(start_step)
        forced = int(forced_step)
        if forced <= start:
            forced = start + 1
        self.start_step = start
        self.forced_step = forced
        self.assembly_step = forced if assembly_step is None else min(forced, max(0, int(assembly_step)))

    @property
    def midpoint(self):
        return (self.start_step + self.forced_step) / 2.0

    def probability(self, step):
        value = float(step)
        if not math.isfinite(value) or value < self.start_step:
            return 0.0
        if value >= self.forced_step:
            return 0.5
        span = float(self.forced_step - self.start_step)
        half = span / 2.0
        steep = LOGISTIC_STEEP / span
        low = _sigmoid(-steep * half)
        high = _sigmoid(steep * half)
        raw = _sigmoid(steep * (value - self.midpoint))
        probability = 0.5 * (raw - low) / (high - low)
        return float(min(0.5, max(0.0, probability)))


def band_point(direction, half_width, half_height, size, margin=40.0):
    """Point halfway through the ring band along ``direction`` from centre."""
    dx, dy = float(direction[0]), float(direction[1])
    norm = math.hypot(dx, dy)
    if not math.isfinite(norm) or norm < 1e-9:
        return None
    dx, dy = dx / norm, dy / norm
    ax, ay = abs(dx), abs(dy)
    infinity = float("inf")
    inner = min(half_width / ax if ax > 1e-9 else infinity,
                half_height / ay if ay > 1e-9 else infinity)
    outer = min((size[0] / 2.0 - margin) / ax if ax > 1e-9 else infinity,
                (size[1] / 2.0 - margin) / ay if ay > 1e-9 else infinity)
    if not (outer > inner):
        return None
    radius = inner + 0.5 * (outer - inner)
    return np.array([radius * dx, radius * dy], dtype=float)


def passes_near_center(start, goal, radius):
    """True when the straight chord passes within ``radius`` of the centre."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    direction = goal - start
    length_sq = float(direction @ direction)
    if length_sq < 1e-9:
        return float(np.linalg.norm(start)) <= float(radius)
    t = float(np.clip(-(start @ direction) / length_sq, 0.0, 1.0))
    closest = start + t * direction
    return float(np.linalg.norm(closest)) <= float(radius)


def _free_point(grid, ideal, blocked, radius_px):
    """Nearest known-free grid point to ``ideal`` within ``radius_px``."""
    center = grid.index(ideal)
    span = int(math.ceil(radius_px / grid.cell)) + 1
    best_key = None
    best = None
    for d_row in range(-span, span + 1):
        for d_col in range(-span, span + 1):
            row, col = center[0] + d_row, center[1] + d_col
            if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
                continue
            if blocked[row, col] or grid.logodds[row, col] > 0.3:
                continue
            point = grid.point((row, col))
            distance = float(np.hypot(*(point - ideal)))
            if distance > radius_px:
                continue
            key = (distance, -float(grid.coverage[row, col]))
            if best_key is None or key < best_key:
                best_key, best = key, point
    return best


def opposite_band_goal(grid, position, region, margin=40.0,
                       angular_offsets_deg=(0, 12, -12, 24, -24, 36, -36),
                       snap_radius=90.0, comm_radius=float(RANGE_COMMUNICATION)):
    """Choose a free point on the ring opposite the current position.

    ``region`` is the drone's hard candidate region ``(xmin, ymin, xmax, ymax,
    include_inside)``.  Only ring-owning drones (``include_inside == False``)
    may cross; drone 0 returns ``None`` so its centre duty is unchanged.
    """
    if region is None or len(region) != 5:
        return None
    x_min, y_min, x_max, y_max, include_inside = region
    if include_inside:
        return None
    half_width = max(1.0, (float(x_max) - float(x_min)) / 2.0)
    half_height = max(1.0, (float(y_max) - float(y_min)) / 2.0)
    position = np.asarray(position, dtype=float)
    if position.shape != (2,) or not np.all(np.isfinite(position)):
        return None

    norm = float(np.hypot(position[0], position[1]))
    if norm < 1e-6:
        base_angle = math.pi * 0.5
    else:
        base_angle = math.atan2(position[1], position[0]) + math.pi

    blocked = np.asarray(grid.blocked(False), dtype=bool)
    for offset_deg in angular_offsets_deg:
        angle = base_angle + math.radians(float(offset_deg))
        ideal = band_point((math.cos(angle), math.sin(angle)),
                           half_width, half_height, grid.size, margin)
        if ideal is None:
            continue
        point = _free_point(grid, ideal, blocked, snap_radius)
        if point is None:
            continue
        if x_min <= point[0] <= x_max and y_min <= point[1] <= y_max:
            continue
        if not passes_near_center(position, point, 0.85 * float(comm_radius)):
            continue
        return point
    return None


def center_reachable_goal(grid, position):
    """Nearest navigable point to map center in this drone's free component.

    The disposal center can occupy (0, 0), so targeting that coordinate
    directly would send A* toward a blocked cell.
    """
    blocked = grid.blocked(False)
    start = grid.index(position)
    blocked[start] = False
    _, labels = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=4)
    reachable = labels == labels[start]
    # Prefer observed free cells over unexplored cells when meeting centrally.
    free = reachable & (grid.logodds < -0.3)
    cells = np.argwhere(free if np.any(free) else reachable)
    points = (cells[:, ::-1] + 0.5) * grid.cell - grid.size / 2
    return grid.point(tuple(cells[np.argmin(np.sum(points * points, axis=1))]))
