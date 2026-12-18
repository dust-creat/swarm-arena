# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Observed obstacle geometry for blue bomb retrieval difficulty.

The input is the already body-inflated, public red-fused navigation map.
Cargo clearance therefore uses the *additional* payload footprint, not a
second inflation from raw wall geometry. Obstacles and traversal evidence
come only from sensors; no opponent state or simulator truth is used.
"""
from __future__ import annotations

import heapq
import math

import cv2
import numpy as np


class BlueAccessModel:
    """Observed routes and two-sided narrow passages, not wall proximity."""

    # The blue reference navigation applies a 42px cargo footprint and an
    # 11.5px unloaded footprint. The input has already been unloaded-inflated.
    UNLOADED_CLEARANCE = 11.5
    LOADED_CLEARANCE = 42.0
    EXTRA_CARGO_CLEARANCE = LOADED_CLEARANCE - UNLOADED_CLEARANCE
    STEPS = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
             (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)))

    def __init__(self, nav_grid, resolution, hub_px):
        nav = np.asarray(nav_grid, dtype=np.int8)
        self.resolution = float(resolution)
        self.shape = nav.shape
        self.known = nav == 0
        free = nav != 1
        self.dist = np.full(self.shape, np.inf, dtype=np.float32)
        self.loaded_dist = np.full(self.shape, np.inf, dtype=np.float32)
        self.constrained = np.zeros(self.shape, dtype=np.float32)
        self.unknown = np.zeros(self.shape, dtype=np.float32)
        self.loaded_unknown = np.zeros(self.shape, dtype=np.float32)
        self.clearance = np.zeros(self.shape, dtype=np.float32)
        self.local_pinch = self._two_sided_pinch(nav)
        self.cargo_standoff = np.full(self.shape, np.inf, dtype=np.float32)
        self.stats = {'reached_cells': 0, 'loaded_reached_cells': 0,
                      'unknown_path_fraction': 0.0, 'cargo_hub_exits': 0}
        if not np.any(self.known) or hub_px is None:
            return

        padded = cv2.copyMakeBorder(free.astype(np.uint8), 1, 1, 1, 1,
                                    cv2.BORDER_CONSTANT, value=0)
        self.clearance = np.maximum(0.0, cv2.distanceTransform(
            padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            * self.resolution - .5 * self.resolution)
        hr = float(hub_px[1]) / self.resolution
        hc = float(hub_px[0]) / self.resolution
        rr, cc = np.nonzero(self.known)
        sq = (rr - hr) ** 2 + (cc - hc) ** 2
        nearest = float(sq.min())
        sources = [(int(rr[i]), int(cc[i]))
                   for i in np.flatnonzero(sq <= nearest + 2.0)]
        (self.dist, self.constrained, self.unknown,
         n) = self._flood(free, sources, self.local_pinch)

        # Cargo is picked up / disposed at the accessible perimeter of the
        # solid hub, not at its blocked centre. Each cargo component must have
        # an unloaded observed approach from the hub. Seed its nearest dock
        # only if that approach is within one payload diameter of the nearest
        # feasible dock: otherwise it is behind a choke, not a hub exit.
        cargo_free = free & (self.clearance >= self.EXTRA_CARGO_CLEARANCE)
        reachable = cargo_free & np.isfinite(self.dist)
        loaded_sources = []
        if reachable.any():
            count, labels = cv2.connectedComponents(cargo_free.astype(np.uint8), 8)
            dock_candidates = []
            for component in range(1, count):
                cells = np.argwhere(reachable & (labels == component))
                if not len(cells):
                    continue
                lengths = self.dist[cells[:, 0], cells[:, 1]]
                i = int(np.argmin(lengths))
                dock_candidates.append((float(lengths[i]), tuple(map(int, cells[i]))))
            if dock_candidates:
                best = min(d for d, _ in dock_candidates)
                loaded_sources = [p for d, p in dock_candidates
                                  if d <= best + 2 * self.EXTRA_CARGO_CLEARANCE]
        (self.loaded_dist, _, self.loaded_unknown,
         nl) = self._flood(cargo_free, loaded_sources, None)
        # A bomb can be grasped from *beside* its centre. How far the closest
        # hub-connected cargo-clear pose lies matters more than simply being
        # near one wall. Bomb radius (12px) plus unloaded body radius (~10px)
        # provides the physically grounded contact distance.
        connected = np.isfinite(self.loaded_dist)
        if connected.any():
            self.cargo_standoff = cv2.distanceTransform(
                (~connected).astype(np.uint8), cv2.DIST_L2, 5
            ) * self.resolution
        else:
            self.cargo_standoff = np.full(self.shape, np.inf, np.float32)
        reached = np.isfinite(self.dist)
        self.stats = {
            'reached_cells': n, 'loaded_reached_cells': nl,
            'unknown_path_fraction': float(np.mean(
                self.unknown[reached] / np.maximum(self.dist[reached], 1.0)))
                if reached.any() else 0.0,
            'cargo_hub_exits': len(loaded_sources),
        }

    @staticmethod
    def _run_lengths(mask, axis):
        """Length of each uninterrupted corridor run along a lattice axis."""
        lines = mask if axis == 1 else mask.T
        width = lines.shape[1]
        indices = np.broadcast_to(np.arange(width), lines.shape)
        gaps = ~lines
        before = np.maximum.accumulate(np.where(gaps, indices, -1), axis=1)
        after = np.minimum.accumulate(
            np.where(gaps, indices, width)[:, ::-1], axis=1)[:, ::-1]
        lengths = np.where(lines, after-before-1, 0)
        return lengths if axis == 1 else lengths.T

    def _two_sided_pinch(self, nav):
        """Two opposing walls AND a sustained corridor, not wall proximity.

        A near-wall corner can have a one-cell wide diagonal pinch without
        meaningfully constraining cargo travel. A long, sub-cargo-width aisle
        cannot be traversed with a normal loaded footprint. Weight the actual
        two-wall width by its contiguous longitudinal length in cargo hulls.
        """
        walls = nav == 1
        h, w = walls.shape
        if not h or not w:
            return np.zeros_like(nav, dtype=np.float32)
        indices = np.broadcast_to(np.arange(w), (h, w))
        left = np.maximum.accumulate(np.where(walls, indices, -1), axis=1)
        right = np.minimum.accumulate(
            np.where(walls, indices, w)[:, ::-1], axis=1)[:, ::-1]
        horizontal_gap = np.where((left >= 0) & (right < w),
                                  (right-left-1) * self.resolution, np.inf)
        transposed = walls.T
        ht, wt = transposed.shape
        ids = np.broadcast_to(np.arange(wt), (ht, wt))
        up = np.maximum.accumulate(np.where(transposed, ids, -1), axis=1)
        down = np.minimum.accumulate(
            np.where(transposed, ids, wt)[:, ::-1], axis=1)[:, ::-1]
        vertical_gap = np.where((up >= 0) & (down < wt),
                                (down-up-1) * self.resolution, np.inf).T
        cargo_width = 2.0 * self.EXTRA_CARGO_CLEARANCE
        # x-limited corridors extend along y; y-limited corridors along x.
        pinch_x = np.clip(1. - horizontal_gap / cargo_width, 0., 1.)
        pinch_y = np.clip(1. - vertical_gap / cargo_width, 0., 1.)
        good = nav == 0
        depth_x = self._run_lengths((pinch_x > 0) & good, axis=0)
        depth_y = self._run_lengths((pinch_y > 0) & good, axis=1)
        pinch = np.maximum(
            pinch_x * np.minimum(1., depth_x * self.resolution /
                                 (2. * self.LOADED_CLEARANCE)),
            pinch_y * np.minimum(1., depth_y * self.resolution /
                                 (2. * self.LOADED_CLEARANCE)))
        pinch[~good] = 0.
        return pinch.astype(np.float32)

    def _flood(self, traversable, sources, pinch):
        rows, cols = traversable.shape
        distances = np.full(self.shape, np.inf, dtype=np.float32)
        constrained = np.zeros(self.shape, dtype=np.float32)
        unknown = np.zeros(self.shape, dtype=np.float32)
        queue = []
        for r, c in sources:
            if traversable[r, c]:
                distances[r, c] = 0.0
                heapq.heappush(queue, (0.0, r, c))
        visited = 0
        while queue:
            distance, row, col = heapq.heappop(queue)
            if distance > float(distances[row, col]) + 1e-4:
                continue
            visited += 1
            for dr, dc, scale in self.STEPS:
                nr, nc = row + dr, col + dc
                if not (0 <= nr < rows and 0 <= nc < cols and traversable[nr, nc]):
                    continue
                if dr and dc and (not traversable[row, nc] or
                                  not traversable[nr, col]):
                    continue
                length = self.resolution * scale
                nd = distance + length
                ncon = float(constrained[row, col]) + (
                    length * float(pinch[nr, nc]) if pinch is not None else 0.)
                nunk = float(unknown[row, col]) + (
                    length if not self.known[nr, nc] else 0.)
                if (nd + 1e-4 < distances[nr, nc] or
                        (abs(nd - float(distances[nr, nc])) <= 1e-4 and
                         (ncon + 1e-4 < constrained[nr, nc] or
                          (abs(ncon - float(constrained[nr, nc])) <= 1e-4 and
                           nunk + 1e-4 < unknown[nr, nc])))):
                    distances[nr, nc] = nd
                    constrained[nr, nc] = ncon
                    unknown[nr, nc] = nunk
                    heapq.heappush(queue, (nd, nr, nc))
        return distances, constrained, unknown, visited

    def sample(self, rows, cols):
        """Unloaded roundtrip, constricted path extent, unknown-route fraction."""
        distances = self.dist[rows, cols]
        valid = np.isfinite(distances)
        return (np.where(valid, 2.0 * distances, 0.0),
                np.where(valid, self.constrained[rows, cols], 0.0),
                np.where(valid, self.unknown[rows, cols] /
                         np.maximum(distances, 1.0), 1.0))

    def site_geometry(self, rows, cols):
        """Cargo detour, two-sided local pinch, verified cargo connectivity."""
        approach = self.dist[rows, cols]
        cargo = self.loaded_dist[rows, cols]
        reached = np.isfinite(approach)
        verified = reached & np.isfinite(cargo)
        detour = np.zeros_like(approach, dtype=np.float32)
        np.subtract(cargo, approach, out=detour, where=verified)
        np.maximum(detour, 0., out=detour)
        local = np.where(reached & self.known[rows, cols],
                         self.local_pinch[rows, cols], 0.)
        return detour, local.astype(np.float32), verified
