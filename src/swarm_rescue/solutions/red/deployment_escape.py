# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Minimal post-deployment escape using only pre-deployment measured clearance.

This is intentionally not a navigation controller.  It remembers one recently
measured, actually travelled clear direction and, immediately after place_bomb,
briefly continues that same direction so the newly deployed non-colliding bomb
cannot trap the lidar origin.  Normal blue A*/track/shield resumes afterwards.
"""
from __future__ import annotations

import math

import numpy as np


class DeploymentEscape:
    SECTOR_HALF_WIDTH = .45
    PREPARE_CLEARANCE = 70.0
    MIN_REMAINING_CLEARANCE = 45.0
    MAX_CACHE_AGE = 30
    MAX_ESCAPE_STEPS = 20
    TARGET_TRAVEL = 30.0
    THRUST = .65

    def __init__(self):
        self._scan = None
        self._scan_step = -10**9
        self._direction = None
        self._travel = 0.0
        self._turn = 0.0
        self._active = False
        self._escape_start = -1
        self._escape_travel = 0.0

    @staticmethod
    def _wrap(value):
        return (value + math.pi) % (2 * math.pi) - math.pi

    def _capture(self, frame):
        try:
            distances = np.asarray(frame.lidar, dtype=float)
            angles = np.asarray(frame.ray_angles, dtype=float)
            odom = np.asarray(frame.odometry, dtype=float)
        except (TypeError, ValueError, AttributeError):
            return False
        if (distances.ndim != 1 or angles.shape != distances.shape or not distances.size
                or odom.shape != (3,) or not np.isfinite(odom).all()
                or not np.isfinite(angles).all() or not np.isfinite(distances).all()
                or np.any(distances < 0) or float(odom[0]) < .5):
            return False
        direction = float(odom[1] - odom[2])
        sector = np.abs((angles - direction + math.pi) % (2 * math.pi) - math.pi) <= self.SECTOR_HALF_WIDTH
        if not np.any(sector) or float(np.min(distances[sector])) <= self.PREPARE_CLEARANCE:
            return False
        self._scan = (distances.copy(), angles.copy())
        self._scan_step = int(frame.step)
        self._direction = direction
        self._travel = 0.0
        self._turn = 0.0
        return True

    def observe(self, frame):
        """Keep one recent measured moving-clear direction before deployment."""
        if self._active:
            return
        try:
            odom = np.asarray(frame.odometry, dtype=float)
        except (TypeError, ValueError, AttributeError):
            return
        if odom.shape == (3,) and np.isfinite(odom).all():
            self._travel += max(0.0, float(odom[0]))
            self._turn += float(odom[2])
        self._capture(frame)

    def prepare_deployment_escape(self, frame):
        """Refresh at the placement edge when possible, then arm the short escape.

        Placement itself is never rejected here.  If the current frame cannot
        refresh the cached direction, a still-recent measured direction is kept.
        """
        self._capture(frame)
        recent = (self._scan is not None and self._direction is not None
                  and int(frame.step) - self._scan_step <= self.MAX_CACHE_AGE)
        self._active = bool(recent)
        self._escape_start = int(frame.step)
        self._escape_travel = 0.0

    @property
    def active(self):
        return self._active

    def command(self, frame):
        """Return a short continuation command, or None when blue control resumes."""
        if not self._active:
            return None
        try:
            odom = np.asarray(frame.odometry, dtype=float)
        except (TypeError, ValueError, AttributeError):
            self._active = False
            return None
        if odom.shape != (3,) or not np.isfinite(odom).all():
            self._active = False
            return None
        self._travel += max(0.0, float(odom[0]))
        self._turn += float(odom[2])
        self._escape_travel += max(0.0, float(odom[0]))
        age = int(frame.step) - self._escape_start
        if age > self.MAX_ESCAPE_STEPS or self._escape_travel >= self.TARGET_TRAVEL:
            self._active = False
            return None

        old_distances, old_angles = self._scan
        direction = self._wrap(float(self._direction) - self._turn)
        delta = np.abs((old_angles - self._turn - direction + math.pi) % (2 * math.pi) - math.pi)
        sector = old_distances[delta <= self.SECTOR_HALF_WIDTH]
        if not sector.size or not np.isfinite(sector).all():
            self._active = False
            return None
        remaining = float(np.min(sector)) - self._travel - 5.0
        if remaining <= self.MIN_REMAINING_CLEARANCE:
            self._active = False
            return None

        # The cached scan handles static geometry.  A freshly sensed drone is the
        # only dynamic veto needed during this very short continuation segment.
        for obj in getattr(frame, "semantic", ()) or ():
            try:
                if (str(obj.entity_type).upper() == "DRONE" and float(obj.distance) <= 35.0
                        and abs(self._wrap(float(obj.angle) - direction)) <= self.SECTOR_HALF_WIDTH):
                    self._active = False
                    return None
            except (TypeError, ValueError, AttributeError):
                continue

        return {
            "forward": float(self.THRUST * math.cos(direction)),
            "lateral": float(self.THRUST * math.sin(direction)),
            "rotation": 0.0,
            "grasper": 0,
        }
