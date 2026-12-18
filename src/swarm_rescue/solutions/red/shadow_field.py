# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Conservative, observation-only hub visibility for bomb placement.

A shadow is a *temporary feasibility constraint*, not a reward. Inferred
thick-wall interiors cannot occlude light: they are hypothetical values, not
measured surfaces. Short/disconnected LiDAR streaks and known-clear cells are
removed before casting rays. This is robust visibility filtering, NOT literal
optical diffraction, and does not claim perfect fake-wall discrimination.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class ShadowField:
    """Angular visibility prior, verified by conservative ray traversal."""

    ANGLE_BINS = 4096
    EDGE_SOFTNESS_PX = 4.0
    MAX_FOOTPRINT_BINS = 16
    # The physical drone diameter is 20px. Shorter isolated observed strokes
    # are not treated as confirmed static occluders; *thin* continuous walls
    # longer than this are retained, regardless of thickness.
    MIN_SUPPORTED_LENGTH = 20
    # A verified wall needs a consistent 4px crossing of the sight ray.  This
    # discounts 1-2px isolated localization ghosts but retains 6px map walls.
    MIN_RAY_INTERSECTION = 4

    def __init__(self, size, blast_radius):
        self.width, self.height = map(int, size)
        self.radius = float(blast_radius)
        if self.width <= 0 or self.height <= 0 or self.radius <= 0:
            raise ValueError('Invalid shadow-field geometry')
        self.membership = None
        self.shadow_mask = None
        self.occluders = None
        self.sun = None
        self.stats = {}

    @staticmethod
    def _bins(dx, dy, bins):
        return (((np.arctan2(dy, dx) + math.pi)
                 * (bins / (2.0 * math.pi))).astype(np.int32) % bins)

    def _wall_envelope(self, cols, rows, cx, cy):
        bins = self.ANGLE_BINS
        dx = cols-cx
        dy = rows-cy
        radius = np.hypot(dx,dy).astype(np.float32)
        index = self._bins(dx, dy, bins)
        nearest = np.full(bins, np.inf, np.float32)
        width = 2.0*math.pi/bins
        steps = np.clip(np.ceil(.5 / np.maximum(radius,1.) / width).astype(np.int32),
                        0, self.MAX_FOOTPRINT_BINS)
        np.minimum.at(nearest, index, radius)
        for step in range(1, int(steps.max())+1 if steps.size else 1):
            active = steps >= step
            if not np.any(active):
                break
            np.minimum.at(nearest, (index[active]+step)%bins, radius[active])
            np.minimum.at(nearest, (index[active]-step)%bins, radius[active])
        return nearest

    def _confirmed_occluders(self, wall_mask, nav_grid=None, resolution=None):
        wall = np.asarray(wall_mask, dtype=np.uint8)
        if wall.shape != (self.height,self.width):
            raise ValueError('wall mask shape disagrees with shadow field')
        # Connect single-pixel scan gaps only. The follow-on line openings
        # remove isolated fragments without eroding genuine thin long walls.
        linked = cv2.morphologyEx(wall, cv2.MORPH_CLOSE,
                                  np.ones((3,3),np.uint8))
        size = self.MIN_SUPPORTED_LENGTH
        horizontal = cv2.morphologyEx(linked, cv2.MORPH_OPEN,
                                      np.ones((1,size),np.uint8))
        vertical = cv2.morphologyEx(linked, cv2.MORPH_OPEN,
                                    np.ones((size,1),np.uint8))
        verified = cv2.bitwise_or(horizontal, vertical)
        if nav_grid is not None:
            nav = np.asarray(nav_grid)
            r = int(resolution)
            expected = (math.ceil(self.height/r),math.ceil(self.width/r))
            if nav.shape != expected:
                raise ValueError('navigation shape disagrees with shadow field')
            # Free-space observations are direct negative evidence.  The
            # inferred wall prior, however, never enters this array.
            free = cv2.resize((nav == 0).astype(np.uint8),
                              (self.width,self.height),interpolation=cv2.INTER_NEAREST)
            verified[free != 0] = 0
        return verified.astype(bool)

    def build(self, wall_mask, sun_position, *, nav_grid=None, resolution=None):
        """Soft [0,1] shadow membership from confirmed observed walls only."""
        if sun_position is None:
            raise ValueError('sun position is needed')
        col,row = map(float,sun_position)
        if not (math.isfinite(col) and math.isfinite(row)):
            raise ValueError('sun position must be finite')
        col = min(max(col,0.),self.width-1.)
        row = min(max(row,0.),self.height-1.)
        walls = self._confirmed_occluders(wall_mask,nav_grid,resolution)
        rows,cols = np.nonzero(walls)
        nearest = (self._wall_envelope(cols,rows,col,row) if len(rows) else
                   np.full(self.ANGLE_BINS,np.inf,np.float32))
        rr,cc = np.indices((self.height,self.width),dtype=np.float32)
        distance = np.hypot(cc-col, rr-row)
        sector = self._bins(cc-col,rr-row,self.ANGLE_BINS)
        hidden = (distance > nearest[sector]) & ~walls
        self.membership = cv2.GaussianBlur(hidden.astype(np.float32), (0,0),
                                            self.EDGE_SOFTNESS_PX)
        self.shadow_mask = hidden
        self.occluders = walls
        self.sun = (col,row)
        self.stats = dict(sun_px=[round(col,1),round(row,1)],
                          observed_occluder_pixels=int(walls.sum()),
                          shadow_fraction=round(float(hidden.mean()),4))
        return self.membership

    def is_blocked(self, col, row):
        """Require real wall *thickness*, not a single phantom ray pixel."""
        if self.occluders is None or self.sun is None:
            return False
        cx,cy=self.sun
        length=math.hypot(col-cx,row-cy)
        if length<1:
            return False
        n=min(int(length)+1,4000)
        t=np.linspace(0.,1.,n)
        xs=np.clip(np.rint(cx+(col-cx)*t).astype(np.int32),0,self.width-1)
        ys=np.clip(np.rint(cy+(row-cy)*t).astype(np.int32),0,self.height-1)
        hits=self.occluders[ys,xs].astype(np.uint8)
        if hits.sum()<self.MIN_RAY_INTERSECTION:
            return False
        runs=np.convolve(hits,np.ones(self.MIN_RAY_INTERSECTION,np.uint8),mode='valid')
        return bool(np.any(runs>=self.MIN_RAY_INTERSECTION))
