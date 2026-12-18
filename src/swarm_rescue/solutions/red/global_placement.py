# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Joint marginal wall coverage and observed cargo-access difficulty.

Both values derive from fused sensor evidence. No hidden truth, occlusion
feature, or fabricated cargo path enters the selection objective.
"""
from __future__ import annotations

import hashlib
import os
import math
import time

import cv2
import numpy as np

from .blue_access import BlueAccessModel
from .thickwall import ThickWallInference
from .submission import closed_playground_boundary_mask


class GlobalBombMissionPlanner:
    """Plan expected blast union on public fused sensor geometry."""

    PROTOCOL = "red-global-bomb-v3"
    MAX_SITES = 24
    MAX_TEAM = 32
    MIN_COMPONENT_PIXELS = 8
    MIN_SITE_SEPARATION = 32.0
    SITE_FULFILLED_TOLERANCE = 50.0
    BODY_CLEARANCE = 14.0
    BOUNDARY_WALL_WEIGHT = 0.5
    # Measured disposal-center rim is non-scoring wall-like sensor clutter.
    # Only the *planning value* is reduced; mapping/submission stay unchanged.
    DISPOSAL_RIM_WEIGHT = 0.1
    DISPOSAL_RIM_WIDTH_PX = 14
    # The calibrated wall band can drift a couple of pixels away from the true
    # frame, so the discount follows the frame instead of an exact 6 px raster.
    BOUNDARY_DISCOUNT_MARGIN_PX = 2
    CORNER_MIN_ARM_PX = 15
    CORNER_THICKNESS_FACTOR = 3.0

    def __init__(self, size, team_size, resolution=8, blast_radius_ratio=.12,
                 support_threshold=2.5, navigation_preinflated=False):
        self.width, self.height = map(int, size)
        self.team_size = int(team_size)
        self.resolution = int(resolution)
        self.support_threshold = float(support_threshold)
        self.navigation_preinflated = bool(navigation_preinflated)
        self.radius = max(1, int(round(float(blast_radius_ratio)
                                      * min(self.width, self.height))))
        self._boundary_mask = closed_playground_boundary_mask(
            (self.height, self.width)
        )
        if (self.width <= 0 or self.height <= 0 or self.resolution <= 0
                or not 1 <= self.team_size <= self.MAX_TEAM
                or not math.isfinite(self.support_threshold)
                or self.support_threshold <= 0):
            raise ValueError("Invalid global placement geometry")
        y, x = np.ogrid[-self.radius:self.radius + 1,
                        -self.radius:self.radius + 1]
        self._blast_kernel = ((x * x + y * y) <= self.radius * self.radius).astype(np.float32)
        self._cached = None
        self._access_cache = None
        self.thickwall = ThickWallInference(size, resolution, support_threshold)
        self.stats = dict(plans=0, plan_ms=0.0, calibrated_wall_pixels=0,
                          walkable_cells=0, selected_sites=0,
                          rejected_packets=0, adopted_packets=0,
                          blue_model_ms=0.0,
                          plan_diagnostics={})

    # ------------------------------------------------------------------
    # Conservative wall-value reconstruction.
    # ------------------------------------------------------------------
    @staticmethod
    def _skeleton(binary):
        image = np.asarray(binary, dtype=np.uint8).copy()
        skeleton = np.zeros_like(image)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        # Sensor walls are thin.  A hard cap keeps malformed maps bounded.
        for _ in range(48):
            if not np.any(image):
                break
            eroded = cv2.erode(image, element)
            opened = cv2.dilate(eroded, element)
            skeleton |= cv2.subtract(image, opened)
            image = eroded
        return skeleton

    @staticmethod
    def _run_length(mask, axis):
        """Contiguous 1-run length containing each pixel, along ``axis``."""
        lines = mask if axis == 1 else np.swapaxes(mask, 0, 1)
        width = lines.shape[1]
        index = np.arange(width)
        zeros = lines == 0
        last_zero = np.maximum.accumulate(np.where(zeros, index, -1), axis=1)
        next_zero = np.minimum.accumulate(
            np.where(zeros, index, width)[:, ::-1], axis=1)[:, ::-1]
        run = next_zero - last_zero - 1
        run[zeros] = 0
        return run if axis == 1 else np.swapaxes(run, 0, 1)

    def wall_corners(self, wall_support):
        """Wall intersections, as ``(col, row)`` pixels.

        A fixed arm-length threshold cannot separate a real crossing from a
        straight support band: once the sensed band is thicker than the
        threshold, every pixel of the band looks like an intersection (which is
        exactly how the previous corner bonus came to double the whole arena
        frame).  The threshold is therefore derived from the measured band
        thickness, and a corner needs both a long horizontal and a long vertical
        run -- straight walls and wall ends can never satisfy both.
        """
        binary = (np.asarray(wall_support) >= self.support_threshold).astype(np.uint8)
        if not np.any(binary):
            return ()
        distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        thickness = 2.0 * float(np.median(distance[binary > 0]))
        length = max(self.CORNER_MIN_ARM_PX,
                     int(round(self.CORNER_THICKNESS_FACTOR * thickness)))
        horizontal = self._run_length(binary, axis=1)
        vertical = self._run_length(binary, axis=0)
        corners = ((binary > 0) & (horizontal >= length)
                   & (vertical >= length)).astype(np.uint8)
        if not np.any(corners):
            return ()
        count, _labels, _stats, centroids = cv2.connectedComponentsWithStats(
            corners, 8
        )
        return tuple((int(round(centroids[index, 0])),
                      int(round(centroids[index, 1])))
                     for index in range(1, count))

    def calibrated_wall_value(self, wall_support, nav_grid=None, disposal_bbox=None):
        """Return a conservative ~physical-width wall value raster.

        Raw fused support can create thick localization bands, which would make
        the marginal-gain predictor strongly optimistic.  Thresholded components
        are skeletonized then re-expanded to five pixels (the public maps use
        roughly six-pixel physical walls), so band thickness cannot multiply
        predicted reward.  Confidence only modulates this geometry.
        """
        support = np.asarray(wall_support, dtype=np.float32)
        if support.shape != (self.height, self.width) or not np.isfinite(support).all():
            raise ValueError("wall_support shape/values disagree with map")
        binary = (support >= self.support_threshold).astype(np.uint8)
        count, labels, component_stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count > 1:
            keep = np.zeros(count, np.uint8)
            keep[1:] = (component_stats[1:, cv2.CC_STAT_AREA]
                        >= self.MIN_COMPONENT_PIXELS).astype(np.uint8)
            binary = keep[labels]
        skeleton = self._skeleton(binary)
        if not np.any(skeleton) and np.any(binary):
            skeleton = binary
        physical = cv2.dilate(skeleton, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32)

        # Predict solid interiors from corners/rings. Closed rectangles carry
        # full value under the competition's connected-space rule; incomplete
        # outlines are weighted. Never write these predictions to the map.
        if nav_grid is None:
            nav_grid = np.full((math.ceil(self.height / self.resolution),
                                math.ceil(self.width / self.resolution)),
                               -1, dtype=np.int8)
        inferred = self.thickwall.wall_prior(support, nav_grid)

        # Repeated scans should not make one physical wall worth multiple walls.
        # Interior value has already been weighted by geometric evidence.
        confidence = np.clip(support / max(self.support_threshold * 2.0, 1e-6), 0.0, 1.0)
        confidence = cv2.GaussianBlur(confidence, (0, 0), 1.2)
        observed = physical * (0.60 + 0.40 * confidence)
        value = np.maximum(observed, inferred)
        self.stats["thickwall_candidates"] = [
            {"box": candidate.box, "confidence": candidate.confidence,
             "sides": tuple(round(v, 2) for v in candidate.sides)}
            for candidate in self.thickwall.candidates
        ]
        # The scorer discounts the actual ClosedPlayground frame and nothing
        # else.  Apply the weight once, on the frame grown by the calibration
        # drift, so corners stay at 0.5 rather than being multiplied twice and
        # thick sensor bands cannot leak undiscounted frame pixels.
        margin = self.BOUNDARY_DISCOUNT_MARGIN_PX
        discount = cv2.dilate(
            self._boundary_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2),
        ).astype(bool)
        value[discount] *= self.BOUNDARY_WALL_WEIGHT

        # Position comes from live semantic sensor / shared observed bounding
        # box, never from hidden map coordinates. Penalize the observed box and
        # its 14 px physical rim, without changing what is submitted as walls.
        if disposal_bbox is not None:
            try:
                left, top, right, bottom = map(float, disposal_bbox)
            except (TypeError, ValueError):
                raise ValueError("disposal_bbox must contain four coordinates") from None
            if not all(map(math.isfinite, (left, top, right, bottom))) or right <= left or bottom <= top:
                raise ValueError("invalid disposal_bbox")
            x0, y0 = max(0, int(math.floor(left))), max(0, int(math.floor(top)))
            x1, y1 = min(self.width, int(math.ceil(right))), min(self.height, int(math.ceil(bottom)))
            if x1 > x0 and y1 > y0:
                region = np.zeros((self.height, self.width), dtype=np.uint8)
                region[y0:y1, x0:x1] = 1
                r = self.DISPOSAL_RIM_WIDTH_PX
                rim = cv2.dilate(region, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
                value[rim] *= self.DISPOSAL_RIM_WEIGHT

        self.stats["calibrated_wall_pixels"] = int(np.count_nonzero(value))
        return value.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # Reachability on the public coarse grid.
    # ------------------------------------------------------------------
    def walkable(self, nav_grid):
        grid = np.asarray(nav_grid, dtype=np.int8)
        expected = (math.ceil(self.height / self.resolution),
                    math.ceil(self.width / self.resolution))
        if grid.shape != expected:
            raise ValueError("navigation grid shape disagrees with map")
        if self.navigation_preinflated:
            return grid == 0
        inflation = max(1, math.ceil(self.BODY_CLEARANCE / self.resolution))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (2 * inflation + 1, 2 * inflation + 1))
        occupied = cv2.dilate((grid == 1).astype(np.uint8), kernel) > 0
        return (grid == 0) & ~occupied

    def _world(self, row, col):
        x = (col * self.resolution
             + min((col + 1) * self.resolution, self.width)) / 2 - self.width / 2
        y = self.height / 2 - (row * self.resolution
             + min((row + 1) * self.resolution, self.height)) / 2
        return float(x), float(y)

    # ------------------------------------------------------------------
    # Greedy maximum coverage and balanced ownership.
    # ------------------------------------------------------------------
    def _exclude_existing_coverage(self, value, placements):
        result = value.copy()
        for point in placements:
            try:
                x, y = map(float, point)
                if not math.isfinite(x) or not math.isfinite(y):
                    continue
            except (TypeError, ValueError, IndexError):
                continue
            col = int(round(x + self.width / 2))
            row = int(round(self.height / 2 - y))
            if 0 <= col < self.width and 0 <= row < self.height:
                cv2.circle(result, (col, row), self.radius, 0.0, -1)
        return result

    def _marginal_gain(self, value, col, row):
        """Exact observed-wall sum inside the pixel blast disk."""
        col, row = int(round(col)), int(round(row))
        radius = self.radius
        r0, r1 = max(0, row-radius), min(self.height, row+radius+1)
        c0, c1 = max(0, col-radius), min(self.width, col+radius+1)
        if r0 >= r1 or c0 >= c1:
            return 0.0
        mask = self._blast_kernel[r0-row+radius:r1-row+radius,
                                  c0-col+radius:c1-col+radius]
        return float(np.sum(value[r0:r1, c0:c1] * mask, dtype=np.float64))

    def significant_new_placement_loss(self, point, new_events, confirmed_positions):
        """Evaluate changed wall value only in one target's blast footprint.

        A newly reported explosion need not cause a full-plan rebuild.  Compare
        the current site's available observed wall value before and after the
        new records; other already-known placements stay excluded in both.
        """
        if self._cached is None:
            return False
        if not any(math.dist(point, event[2:4]) < 2 * self.radius
                   for event in new_events):
            return False
        x, y = map(float, point)
        col = int(round(x + self.width / 2))
        row = int(round(self.height / 2 - y))
        radius = self.radius
        r0, r1 = max(0, row - radius), min(self.height, row + radius + 1)
        c0, c1 = max(0, col - radius), min(self.width, col + radius + 1)
        if r0 >= r1 or c0 >= c1:
            return False
        value = self._cached['value'][r0:r1, c0:c1]
        target_mask = self._blast_kernel[
            r0-row+radius:r1-row+radius, c0-col+radius:c1-col+radius] > 0
        yy, xx = np.ogrid[r0:r1, c0:c1]
        novel = {(float(event[2]), float(event[3])) for event in new_events}
        old_mask = target_mask.copy()
        for px, py in confirmed_positions:
            if (px, py) in novel:
                continue
            pc, pr = px + self.width / 2, self.height / 2 - py
            if (pc - col)**2 + (pr - row)**2 <= (2*radius)**2:
                old_mask &= (xx - pc)**2 + (yy - pr)**2 > radius**2
        before = float(np.sum(value[old_mask], dtype=np.float64))
        if before <= 0:
            return False
        after_mask = old_mask
        for px, py in novel:
            pc, pr = px + self.width / 2, self.height / 2 - py
            if (pc - col)**2 + (pr - row)**2 <= (2*radius)**2:
                after_mask &= (xx - pc)**2 + (yy - pr)**2 > radius**2
        remaining = float(np.sum(value[after_mask], dtype=np.float64))
        return remaining < 0.45 * before

    def _refine_gains(self, value, gains, valid, cols, rows,
                      blue_difficulty=None, wall_target=None, bomb_count=1):
        """Exact pixel disks for spatially diverse wall AND difficulty options.

        Ranking on coarse wall coverage alone discarded narrow sites before
        their difficulty was ever considered.  Three shortlists (coverage,
        opponent difficulty, and their joint rank) retain both types while
        bounding expensive high-resolution disk sums per greedy iteration.
        """
        eligible = np.flatnonzero(valid & np.isfinite(gains) & (gains > 0))
        refined = np.zeros_like(gains)
        exact = np.zeros_like(valid)
        if not len(eligible):
            return refined, exact
        b = np.zeros_like(gains, dtype=np.float64) if blue_difficulty is None else np.maximum(
            0., np.asarray(blue_difficulty, dtype=np.float64))
        reference = (float(wall_target) if wall_target is not None else
                     float(np.max(gains[eligible])))
        joint = gains.astype(np.float64) / max(reference, 1e-9)
        if np.any(b[eligible] > 0):
            joint = joint + b / max(1, int(bomb_count))
        # Spatial diversity is tied to blast-footprint scale, not to an
        # arbitrary map-dependent shortlist of 32 adjacent 8px sites.
        spacing2 = max(self.MIN_SITE_SEPARATION, .5 * self.radius) ** 2
        shortlist = set()
        x = np.asarray(cols, dtype=np.float64)
        y = np.asarray(rows, dtype=np.float64)
        for rank in (gains, b, joint):
            order = eligible[np.argsort(rank[eligible], kind='stable')[::-1]]
            accepted = []
            available = ~(rank[order] <= 0)
            while len(accepted) < 32 and np.any(available):
                i = order[np.flatnonzero(available)[0]]
                accepted.append(int(i))
                # Suppress all neighbors of each accepted point at once.
                # This preserves the old sorted greedy selection exactly.
                available &= ((x[order]-x[i])**2 +
                              (y[order]-y[i])**2 >= spacing2)
                available[order == i] = False
            shortlist.update(accepted)
        for i in shortlist:
            refined[i] = self._marginal_gain(value, cols[i], rows[i])
            exact[i] = refined[i] > 1e-6
        return refined, exact

    def _marginal_blue_difficulty(self, blue_difficulty, cells, nav_grid,
                                  occupied_sites):
        """Count newly exposed *pickup geometry*, not the same choke repeatedly.

        A constrained passage is scored by V10 only when it continues for
        two loaded hull radii (see BlueAccessModel._two_sided_pinch).
        Accordingly the supporting manoeuvring region extends that same
        physical length, not an invented inter-bomb exclusion threshold.
        Two bombs sampling the same observed walkable
        neighbourhood cannot each claim its full local-pinch advantage.
        This changes the *objective*, not the legal inter-bomb separation;
        independent wall coverage can still justify neighbouring sites.

        Use observed free cells only.  An unobserved cell cannot create
        accessible pickup geometry, and hidden simulator truth is never read.
        """
        if not occupied_sites or not np.any(blue_difficulty):
            return blue_difficulty
        known_free = (np.asarray(nav_grid) == 0).astype(np.float32)
        # Convert the physical loaded hull footprint to grid coordinates.
        r = (2.0 * float(BlueAccessModel.LOADED_CLEARANCE)
             / self.resolution)
        rr, cc = np.mgrid[-math.ceil(r):math.ceil(r)+1,
                          -math.ceil(r):math.ceil(r)+1]
        footprint = ((rr * rr + cc * cc) <= r * r).astype(np.float32)
        claimed = np.zeros_like(known_free, dtype=np.uint8)
        radius_cells = footprint.shape[0] // 2
        h, w = claimed.shape
        for x, y in occupied_sites:
            # The selected point is already the centre of a navigation cell.
            col = int(float(x) // self.resolution)
            row = int(float(y) // self.resolution)
            r0, r1 = max(0, row-radius_cells), min(h, row+radius_cells+1)
            c0, c1 = max(0, col-radius_cells), min(w, col+radius_cells+1)
            if r0 < r1 and c0 < c1:
                footprint_part = footprint[
                    r0-row+radius_cells:r1-row+radius_cells,
                    c0-col+radius_cells:c1-col+radius_cells]
                claimed[r0:r1, c0:c1] |= footprint_part.astype(np.uint8)
        # For near-boundary and wall-adjacent sites, the denominator is their
        # *actual observed free* pickup neighbourhood, not a full disk.
        total = cv2.filter2D(known_free, cv2.CV_32F, footprint,
                             borderType=cv2.BORDER_CONSTANT)
        fresh = cv2.filter2D(known_free * (claimed == 0), cv2.CV_32F,
                             footprint, borderType=cv2.BORDER_CONSTANT)
        rows, cols = cells[:, 0], cells[:, 1]
        novel = np.divide(fresh[rows, cols], total[rows, cols],
                          out=np.zeros(len(cells), dtype=np.float32),
                          where=total[rows, cols] > 0)
        return (np.asarray(blue_difficulty, dtype=np.float32) *
                np.clip(novel, 0., 1.)).astype(np.float32)

    @staticmethod
    def _joint_utility(gains, valid, blue_difficulty=None,
                       wall_target=None, bomb_count=1):
        """Marginal change in the two equally weighted contest components.

        Wall gain is expressed as a fraction of the *whole wall-only reference
        plan* on this observation, not divided by the largest candidate on
        each greedy pass. Difficulty is a physical 0..1 observable cargo-
        constraint index, averaged over the number of bombs. Neither can be
        made arbitrarily powerful by per-candidate max normalization.
        """
        utility = np.full(len(gains), -np.inf, dtype=np.float64)
        eligible = np.flatnonzero(valid)
        if not len(eligible):
            return utility
        wall = np.maximum(0., np.asarray(gains[eligible], np.float64))
        denominator = (float(wall_target) if wall_target is not None
                       else float(np.max(wall)))
        utility[eligible] = wall / max(1e-9, denominator)
        if blue_difficulty is not None:
            blue = np.clip(np.asarray(blue_difficulty[eligible], np.float64), 0., 1.)
            utility[eligible] += blue / max(1, int(bomb_count))
        return utility

    def _wall_only_reference(self, initial_fine, cells, cols, rows, count):
        """Observed wall-only greedy objective at the same placement capacity.

        Uses the exact blast disk on a spatially diverse coarse shortlist.
        This is an internal calibration, not a ground-truth map optimum.
        """
        rest = initial_fine.copy()
        coarse = self._coarse_wall_value(rest, self._cached['shape'])
        enabled = np.ones(len(cells), dtype=bool)
        total = 0.
        for _ in range(count):
            gains = cv2.filter2D(coarse, cv2.CV_32F, self._cached['kernel'],
                                 borderType=cv2.BORDER_CONSTANT)[cells[:, 0], cells[:, 1]]
            exact, eligible = self._refine_gains(rest, gains, enabled, cols, rows)
            if not np.any(eligible):
                break
            index = int(np.argmax(exact))
            if exact[index] <= 0:
                break
            total += float(exact[index])
            x, y = float(cols[index]), float(rows[index])
            cv2.circle(rest, (int(round(x)), int(round(y))), self.radius, 0., -1)
            coarse = self._coarse_wall_value(rest, self._cached['shape'])
            enabled &= (cols - x)**2 + (rows - y)**2 >= self.MIN_SITE_SEPARATION ** 2
        return total

    def _blue_site_value(self, access, cell_r, cell_c):
        """Direct evidence of constricted cargo routes; no near-wall reward.

        A site beside one wall is not a narrow passage. Two-sided free-width
        pinch and verified cargo detour are distinct observable geometric
        mechanisms. An unknown/unreachable approach
        does not acquire a synthetic difficulty bonus.
        """
        roundtrip, narrow, unknown = access.sample(cell_r, cell_c)
        detour, local, loaded_verified = access.site_geometry(cell_r, cell_c)
        evidence = np.clip(1. - unknown, 0., 1.)
        # A choke shared by every path leaving the disposal hub does not
        # distinguish bomb locations. The physical pinch *at the site* does.
        pickup_contact = 12.0 + 10.0  # public bomb radius + unloaded drone radius
        cargo_gap = np.maximum(
            access.cargo_standoff[cell_r, cell_c] - pickup_contact, 0.)
        # A nearby hub-connected cargo pose means that a corner/one-sided
        # wall does not actually require carrying cargo through the pinch.
        pinch = local * np.clip(
            cargo_gap / (2.0 * access.EXTRA_CARGO_CLEARANCE), 0., 1.)
        # Use an arena-scale travel delay: dividing by the short approach
        # to the disposal hub made a harmless 11px offset at its boundary a
        # "maximum difficulty" bomb (observed in the synthetic benchmark).
        # The excess route itself is in world pixels and the map diagonal
        # is the actual physical mission scale.
        map_diagonal = math.hypot(self.width, self.height)
        loaded_path = access.loaded_dist[cell_r, cell_c]
        loaded_known = np.where(
            loaded_verified,
            1. - access.loaded_unknown[cell_r, cell_c] /
            np.maximum(loaded_path, 1.), 0.)
        cargo_detour = np.where(loaded_verified,
                                np.clip(detour / map_diagonal, 0., 1.) *
                                np.clip(loaded_known, 0., 1.), 0.)
        difficulty = np.maximum(pinch, cargo_detour) * evidence
        return difficulty.astype(np.float32), (roundtrip, narrow, unknown,
                                                detour, local, loaded_verified)

    def _candidate_samples(self, candidate_mask):
        cells = np.argwhere(candidate_mask)
        if not len(cells):
            empty = np.empty(0, np.int32)
            return cells, empty, empty
        fine_rows = np.minimum(
            cells[:, 0] * self.resolution + self.resolution // 2,
            self.height - 1).astype(np.int32)
        fine_cols = np.minimum(
            cells[:, 1] * self.resolution + self.resolution // 2,
            self.width - 1).astype(np.int32)
        return cells, fine_rows, fine_cols

    def _prime(self, wall_support, nav_grid, disposal_bbox=None):
        """Reuse an identical sensor snapshot; rebuild on any input change."""
        walls = np.asarray(wall_support)
        nav = np.asarray(nav_grid, dtype=np.int8)
        bbox = None if disposal_bbox is None else tuple(np.asarray(disposal_bbox).ravel().tolist())
        cached = self._cached
        if (cached is not None and cached.get('disposal_bbox') == bbox
                and np.array_equal(cached['wall_snapshot'], walls)
                and np.array_equal(cached['nav_grid'], nav)):
            return (cached['value'], cached['cells'], cached['fine_rows'],
                    cached['fine_cols'])
        wall_value = self.calibrated_wall_value(wall_support, nav_grid, disposal_bbox)
        walkable = self.walkable(nav_grid)
        self.stats["walkable_cells"] = int(np.count_nonzero(walkable))
        cells, fine_rows, fine_cols = self._candidate_samples(walkable)
        self._cached = dict(value=wall_value, shape=walkable.shape, cells=cells,
                            fine_rows=fine_rows, fine_cols=fine_cols,
                            nav_grid=nav.copy(), wall_snapshot=walls.copy(),
                            disposal_bbox=bbox, kernel=self._coarse_blast_kernel())
        return wall_value, cells, fine_rows, fine_cols

    def _blue_access(self, nav_grid, sun):
        """Reuse Dijkstra fields iff the observed nav grid and hub agree."""
        nav = np.asarray(nav_grid, dtype=np.int8)
        hub = None if sun is None else tuple(float(v) for v in sun)
        entry = self._access_cache
        if (entry is not None and entry[0] == hub
                and np.array_equal(entry[1], nav)):
            return entry[2]
        access = BlueAccessModel(nav, self.resolution, sun)
        self._access_cache = (hub, nav.copy(), access)
        return access

    def _coarse_wall_value(self, value, shape):
        """Aggregate fine calibrated wall value into navigation cells.

        Global bomb candidates already live on the public coarse navigation
        lattice.  Running a 180--270 px disk convolution on the full image for
        every bomb is unnecessarily expensive; summing wall value per nav cell
        preserves the maximum-coverage objective while making each greedy pass
        operate on only ~1/64 as many samples.
        """
        rows, cols = shape
        padded = np.zeros((rows * self.resolution, cols * self.resolution),
                          dtype=np.float32)
        padded[:self.height, :self.width] = np.asarray(value, dtype=np.float32)
        return padded.reshape(rows, self.resolution, cols, self.resolution).sum(axis=(1, 3))

    def _coarse_blast_kernel(self):
        # Candidate centers are cell centres.  A half-cell allowance keeps wall
        # fragments near the exact circular boundary from being systematically
        # under-valued by the coarse approximation.
        radius_cells = int(math.ceil((self.radius + .5 * self.resolution)
                                     / self.resolution))
        yy, xx = np.mgrid[-radius_cells:radius_cells + 1,
                          -radius_cells:radius_cells + 1]
        distance = np.hypot(xx * self.resolution, yy * self.resolution)
        return (distance <= self.radius + .5 * self.resolution).astype(np.float32)

    def _assign_owners(self, sites, primary_count, inventories, positions=None,
                       backup_owners=()):
        capacities = {identifier: max(0, int(inventories.get(identifier, 0)))
                      for identifier in range(self.team_size)}
        # If inventory gossip is incomplete, preserve the standard equal-share
        # competition configuration rather than leaving high-value sites ownerless.
        if sum(capacities.values()) < primary_count:
            missing = primary_count - sum(capacities.values())
            for identifier in range(self.team_size):
                if missing <= 0:
                    break
                add = math.ceil(missing / max(1, self.team_size - identifier))
                capacities[identifier] += add
                missing -= add
        positions = {int(key): value for key, value in (positions or {}).items()
                     if value is not None}
        # A drone's second bomb should continue where its first one is being
        # placed: sites are ranked by gain, so assigning each to the nearest
        # drone at the *previous* target keeps the two stops of one drone in the
        # same part of the map instead of sending it across the arena twice.
        anchor = {identifier: positions.get(identifier)
                  for identifier in range(self.team_size)}
        owners = []
        load = {identifier: 0 for identifier in range(self.team_size)}
        for index, site in enumerate(sites):
            if index < primary_count:
                eligible = [identifier for identifier in range(self.team_size)
                            if capacities[identifier] > 0]
                if not eligible:
                    owner = index % self.team_size
                else:
                    x, y = float(site[0]), float(site[1])

                    def cost(identifier):
                        point = anchor.get(identifier)
                        distance = (math.hypot(x - point[0], y - point[1])
                                    if point is not None else 0.0)
                        return (distance, load[identifier], identifier)

                    owner = min(eligible, key=cost)
                    capacities[owner] -= 1
                    load[owner] += 1
                    anchor[owner] = (x, y)
            else:
                # Each drone receives rotating backup opportunities.  A backup is
                # only used if an owned primary became unreachable or invalid.
                owner = (int(backup_owners[(index - primary_count) % len(backup_owners)])
                         if backup_owners else index % self.team_size)
            owners.append(owner)
        return owners

    def _select_candidate(self, gains, valid, blue_difficulty=None,
                          wall_target=None, bomb_count=1):
        """Choose best measured marginal contest value; break ties by wall."""
        if not np.any(valid):
            raise ValueError('No valid bomb candidates')
        utility = self._joint_utility(gains, valid, blue_difficulty,
                                      wall_target, bomb_count)
        best = float(np.max(utility))
        tied = np.flatnonzero(valid & (utility >= best - 1e-9))
        return int(tied[np.argmax(gains[tied])])

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------
    def build_plan(self, wall_support, nav_grid, desired_count, *, step, source,
                   epoch=0, sun=None, inventories=None,
                   placements=(), reserve_count=None, positions=None,
                   member_mask=None, backup_owners=(), disposal_bbox=None):
        started = time.perf_counter()
        desired_count = max(0, min(int(desired_count), self.MAX_SITES))
        source = int(source)
        if not 0 <= source < self.team_size:
            raise ValueError("Invalid plan source")
        if desired_count <= 0:
            return self._packet(source, step, epoch, (), 0, 0.0, 0.0,
                                member_mask=member_mask)
        inventories = inventories or {}
        reserve_count = (min(self.team_size, self.MAX_SITES - desired_count)
                         if reserve_count is None else max(0, int(reserve_count)))
        total_sites = min(self.MAX_SITES, desired_count + reserve_count)

        wall_value, cells, fine_rows, fine_cols = self._prime(
            wall_support, nav_grid, disposal_bbox)
        remaining_fine = self._exclude_existing_coverage(wall_value, placements)
        kernel = self._cached["kernel"]
        if not len(cells) or not np.any(remaining_fine):
            self.stats["plan_diagnostics"] = self._plan_diagnostics(
                wall_support, wall_value, nav_grid, fine_cols, fine_rows,
                np.zeros(len(cells), dtype=np.float32), (), None)
            return self._packet(source, step, epoch, (), 0,
                                float(wall_value.sum()), 0.0, member_mask=member_mask)

        audit = bool(os.environ.get("SWARM_SITE_AUDIT_DIR"))
        audit_initial = None
        cell_r = cells[:, 0].astype(np.int32)
        cell_c = cells[:, 1].astype(np.int32)
        pixel_cols = fine_cols.astype(np.float32)
        pixel_rows = fine_rows.astype(np.float32)

        model_started = time.perf_counter()
        access = self._blue_access(nav_grid, sun)
        self.stats['blue_model_ms'] = (time.perf_counter() - model_started) * 1000.0
        self._cached['blue_model'] = access
        blue_difficulty, blue_metrics = self._blue_site_value(
            access, cell_r, cell_c)
        (blue_roundtrip, blue_narrow, blue_unknown, blue_detour,
         blue_local_pinch, blue_loaded_verified) = blue_metrics
        # The official wall component is measured relative to a ten-bomb
        # theoretical cover. Estimate that denominator from the *same known
        # walls*, instead of renormalizing the best gain to one every pass.
        wall_target = self._wall_only_reference(
            remaining_fine, cells, pixel_cols, pixel_rows, desired_count)
        self._cached['wall_target'] = wall_target
        self._cached['bomb_count'] = desired_count
        self.stats['wall_only_reference'] = round(float(wall_target), 1)
        self.stats['blue_hub_exits'] = access.stats['cargo_hub_exits']
        self.stats['blue_loaded_reached_cells'] = access.stats['loaded_reached_cells']

        remaining = self._coarse_wall_value(remaining_fine, self._cached["shape"])
        initial_gain_map = cv2.filter2D(remaining, cv2.CV_32F, kernel,
                                        borderType=cv2.BORDER_CONSTANT)
        initial_gains = initial_gain_map[cell_r, cell_c]
        if audit:
            audit_initial = initial_gains.copy()
        candidate_ok = np.ones(len(cell_r), dtype=bool)
        selected = []
        predicted_covered = 0.0
        previous_sites_px = [(float(x) + self.width / 2.0,
                              self.height / 2.0 - float(y))
                             for x, y in placements]
        for iteration in range(total_sites):
            # Difficulty is also a group objective: once a cargo-size pickup
            # neighbourhood has been used, its constriction is not a new
            # independent obstacle for another bomb a few cells away.
            incremental_blue = self._marginal_blue_difficulty(
                blue_difficulty, cells, nav_grid, previous_sites_px)
            gain_map = (initial_gain_map if iteration == 0 else
                        cv2.filter2D(remaining, cv2.CV_32F, kernel,
                                     borderType=cv2.BORDER_CONSTANT))
            gains = gain_map[cell_r, cell_c]
            valid = candidate_ok & np.isfinite(gains)
            gains, valid = self._refine_gains(remaining_fine, gains, valid,
                                             pixel_cols, pixel_rows,
                                             incremental_blue, wall_target, desired_count)
            if not np.any(valid):
                break
            if float(np.max(gains[valid])) <= 1e-6:
                break
            chosen = self._select_candidate(gains, valid, incremental_blue,
                                            wall_target, desired_count)
            px, py = float(pixel_cols[chosen]), float(pixel_rows[chosen])
            gain = float(gains[chosen])
            selected.append((px - self.width / 2.0, self.height / 2.0 - py,
                             gain, float(blue_roundtrip[chosen]),
                             float(blue_narrow[chosen]), float(blue_unknown[chosen]),
                             float(blue_detour[chosen]), float(blue_local_pinch[chosen]),
                             float(blue_difficulty[chosen]),
                             float(incremental_blue[chosen])))
            # Only primary assignments contribute to the published score
            # expectation. Reserve sites are alternatives, not extra bombs.
            if iteration < desired_count:
                predicted_covered += gain
                previous_sites_px.append((px, py))
            cv2.circle(remaining_fine, (int(round(px)), int(round(py))),
                       self.radius, 0.0, -1)
            remaining = self._coarse_wall_value(remaining_fine, self._cached["shape"])
            # Physical deployer minimum is 24px.  Keep extra control margin while
            # still staying close to the scorer's feasible set.
            dx = pixel_cols - px
            dy = pixel_rows - py
            candidate_ok &= (dx * dx + dy * dy >= self.MIN_SITE_SEPARATION ** 2)

        if audit:
            # Evaluation-only input data, never used as control or plan truth.
            self._site_audit = {
                "candidate_xy": np.column_stack((pixel_cols, pixel_rows)).astype(np.int32),
                "initial_gains": audit_initial,
                "blue_roundtrip": blue_roundtrip.copy(),
                "blue_narrow": blue_narrow.copy(),
                "blue_unknown": blue_unknown.copy(),
                "blue_loaded_detour": blue_detour.copy(),
                "blue_local_pinch": blue_local_pinch.copy(),
                "blue_difficulty": blue_difficulty.copy(),
                "selected_blue_base": np.asarray([v[8] for v in selected], dtype=np.float32),
                "selected_blue_marginal": np.asarray([v[9] for v in selected], dtype=np.float32),
                "blue_loaded_verified": blue_loaded_verified.astype(np.uint8),
                "selected_xy": np.asarray(
                    [[round(t[0]+self.width/2), round(self.height/2-t[1])]
                     for t in selected], dtype=np.int32).reshape((-1, 2)),
            }
        self.stats["plan_diagnostics"] = self._plan_diagnostics(
            wall_support, wall_value, nav_grid, pixel_cols, pixel_rows,
            initial_gains, selected, blue_difficulty)
        primary_count = min(desired_count, len(selected))
        owners = self._assign_owners(selected, primary_count, inventories, positions,
                                     backup_owners=backup_owners)
        # The packet order is the execution order. Optimize both ownership and
        # the two-stop route before assigning stable packet site identifiers.
        active = sorted({owner for owner in owners[:primary_count]
                         if positions and positions.get(owner) is not None})
        if active:
            import json
            from .fleet_assignment import navigation_costs, improve_routes
            route_started = time.perf_counter()
            indices = [i for i in range(primary_count) if owners[i] in active]
            local_owner = {d: i for i, d in enumerate(active)}
            costs = navigation_costs(
                self.walkable(nav_grid), [positions[d] for d in active]
                + [selected[i][:2] for i in indices],
                self.width, self.height, self.resolution)
            routes, assignment_stats = improve_routes(
                [local_owner[owners[i]] for i in indices], costs, len(active))
            order = [indices[i] for route in routes for i in route]
            new_owners = [active[d] for d, route in enumerate(routes) for _ in route]
            frozen = [i for i in range(primary_count) if owners[i] not in active]
            order += frozen
            new_owners += [owners[i] for i in frozen]
            selected = [selected[i] for i in order] + selected[primary_count:]
            owners = new_owners + owners[primary_count:]
            assignment_stats.update(total_seconds=time.perf_counter()-route_started,
                                    optimized_members=active, frozen_sites=len(frozen))
            self.stats['fleet_assignment'] = assignment_stats
            print('[fleet-assignment] ' + json.dumps(dict(
                source=source, step=step, **assignment_stats)), flush=True)
        else:
            self.stats['fleet_assignment'] = {'method': 'incomplete_positions_fallback'}
        records = tuple((index, float(site[0]), float(site[1]), float(site[2]),
                         int(owners[index]), bool(index < primary_count))
                        for index, site in enumerate(selected))
        packet = self._packet(source, step, epoch, records, primary_count,
                              float(wall_value.sum()), float(predicted_covered),
                              member_mask=member_mask)
        self.stats["plans"] += 1
        self.stats["selected_sites"] = len(records)
        self.stats["plan_ms"] = (time.perf_counter() - started) * 1000.0
        return packet

    def _plan_diagnostics(self, wall_support, wall_value, nav_grid, pixel_cols,
                          pixel_rows, gains, selected, blue_difficulty):
        """Summarize candidate coverage around wall corners."""
        support = np.asarray(wall_support, dtype=np.float32)
        nav = np.asarray(nav_grid, dtype=np.int8)
        boundary_support = ((support >= self.support_threshold) & self._boundary_mask)
        edge = np.zeros(support.shape, dtype=bool)
        edge_width = min(16, self.width, self.height)
        edge[:edge_width] = True
        edge[-edge_width:] = True
        edge[:, :edge_width] = True
        edge[:, -edge_width:] = True

        candidate_count = int(len(pixel_cols))
        gain_values = np.asarray(gains, dtype=np.float32).reshape(-1)
        max_gain = float(np.max(gain_values)) if gain_values.size else 0.0
        top_candidates = []
        if candidate_count and gain_values.size:
            order = np.argsort(gain_values)[::-1]
            kept = []
            min_sep_sq = self.MIN_SITE_SEPARATION ** 2
            for index in order:
                px, py = int(pixel_cols[index]), int(pixel_rows[index])
                if any((px - qx) ** 2 + (py - qy) ** 2 < min_sep_sq
                       for qx, qy in kept):
                    continue
                kept.append((px, py))
                record = {
                    "px": [px, py],
                    "gain": round(float(gain_values[index]), 2),
                    "gain_fraction": round(float(gain_values[index] / max_gain), 4)
                    if max_gain > 0 else 0.0,
                }
                if blue_difficulty is not None and len(blue_difficulty) > index:
                    record["blue_access_px"] = round(float(blue_difficulty[index]), 2)
                top_candidates.append(record)
                if len(top_candidates) >= 8:
                    break

        corner_records = []
        candidate_px = (np.column_stack((pixel_cols, pixel_rows)) if candidate_count
                        else np.empty((0, 2), np.float32))
        radius = self.radius + 0.5 * self.resolution
        radius_sq = radius * radius
        for jx, jy in self.wall_corners(support):
            local_value = float(np.sum(wall_value[max(0, jy - 8):min(self.height, jy + 9),
                                                  max(0, jx - 8):min(self.width, jx + 9)]))
            record = {
                "px": [jx, jy],
                "near_boundary": bool(jx < 16 or jy < 16 or
                                       jx >= self.width - 16 or jy >= self.height - 16),
                "local_wall_value": round(local_value, 2),
                "candidate_count_within_blast": 0,
                "best_candidate_px": None,
                "best_gain": None,
                "best_gain_fraction": None,
                "nearest_candidate_px": None,
                "nearest_candidate_distance": None,
                "planned_bomb_covers_corner": False,
            }
            if candidate_count:
                delta = (candidate_px.astype(np.float32)
                         - np.array([jx, jy], dtype=np.float32))
                distance_sq = np.sum(delta * delta, axis=1)
                nearest = int(np.argmin(distance_sq))
                record["nearest_candidate_px"] = candidate_px[nearest].astype(int).tolist()
                record["nearest_candidate_distance"] = round(
                    float(np.sqrt(distance_sq[nearest])), 2
                )
                local = np.flatnonzero(distance_sq <= radius_sq)
                record["candidate_count_within_blast"] = int(len(local))
                if len(local):
                    best = int(local[int(np.argmax(gain_values[local]))])
                    best_gain = float(gain_values[best])
                    record["best_candidate_px"] = candidate_px[best].astype(int).tolist()
                    record["best_gain"] = round(best_gain, 2)
                    record["best_gain_fraction"] = (
                        round(best_gain / max_gain, 4) if max_gain > 0 else 0.0
                    )
            for site in selected:
                sx = float(site[0]) + self.width / 2
                sy = self.height / 2 - float(site[1])
                if (sx - jx) ** 2 + (sy - jy) ** 2 <= radius_sq:
                    record["planned_bomb_covers_corner"] = True
                    break
            corner_records.append(record)

        corner_records.sort(key=lambda item: (
            not item["near_boundary"],
            -(item["best_gain"] if item["best_gain"] is not None else -1.0),
            -item["local_wall_value"],
        ))
        diagnostics = {
            "candidate_count": candidate_count,
            "wall_only_reference": self.stats.get('wall_only_reference', 0.),
            "blue_hub_cargo_exits": self.stats.get('blue_hub_exits', 0),
            "blue_loaded_reached_cells": self.stats.get('blue_loaded_reached_cells', 0),
            "all_grid_known_fraction": round(float(np.mean(nav != -1)), 4) if nav.size else 0.0,
            "support_wall_pixels": int(np.count_nonzero(support >= self.support_threshold)),
            "boundary_support_pixels": int(np.count_nonzero(boundary_support)),
            "near_boundary_support_pixels": int(np.count_nonzero((support >= self.support_threshold) & edge)),
            "boundary_wall_value": round(float(np.sum(wall_value[self._boundary_mask])), 2),
            "total_wall_value": round(float(np.sum(wall_value)), 2),
            "single_edge_hypotheses": getattr(self.thickwall, 'single_edge_count', 0),
            "initial_max_gain": round(max_gain, 2),
            "top_candidates": top_candidates,
            "wall_corner_count": len(corner_records),
            "wall_corners": corner_records,
            "blue_fleet_distance_lower_bound_px": round(max(
                max((float(site[3]) * (1.0-float(site[5])) for site in selected),
                    default=0.0),
                sum(float(site[3]) * (1.0-float(site[5])) for site in selected)
                / max(self.team_size, 1)), 1),
            "blue_total_narrow_path_px": round(sum(
                float(site[4]) * (1.0-float(site[5])) for site in selected), 1),
            "selected_sites": [
                {"px": [int(round(site[0] + self.width / 2.0)),
                        int(round(self.height / 2.0 - site[1]))],
                 "gain": round(float(site[2]), 2),
                 "blue_roundtrip_px": round(float(site[3]), 1),
                 "blue_narrow_px": round(float(site[4]), 1),
                 "blue_unknown_fraction": round(float(site[5]), 3),
                 "blue_loaded_detour_px": round(float(site[6]), 1),
                 "blue_local_pinch": round(float(site[7]), 3),
                 "blue_site_value": round(float(site[8]), 3),
                 "blue_marginal_value": round(float(site[9]), 3)}
                for site in selected
            ],
        }
        return diagnostics

    def next_site(self, placements, from_point=None, minimum_gain=8.0,
                  wall_support=None, nav_grid=None, sun=None,
                  prefer_near=False, reachable_cells=None,
                  disposal_bbox=None, excluded=(), travel_distances=None,
                  max_travel_distance=None):
        """Best remaining legal site after the broadcast plan, e.g. on failure.

        A statically reserved backup is chosen before any bomb is placed, so its
        gain is the marginal value left over after the whole primary plan -- it
        is worthless exactly when it is needed.  Recomputing the marginal gain
        against the *current* placements keeps a failed site from collapsing the
        wall score; a mild travel penalty keeps the replacement near the drone.
        An optional navigation-shaped distance field replaces straight-line
        distance and excludes sites outside the caller's remaining travel
        budget. The caller owns placement tolerance and submission reserves.
        """
        if wall_support is not None and nav_grid is not None:
            self._prime(wall_support, nav_grid, disposal_bbox)
        if self._cached is None:
            return None
        cached = dict(self._cached) if reachable_cells is not None else self._cached
        if reachable_cells is not None:
            reachable_candidates = reachable_cells[cached["cells"][:, 0],
                                                   cached["cells"][:, 1]]
            for key in ("cells", "fine_rows", "fine_cols"):
                if key in cached:
                    cached[key] = cached[key][reachable_candidates]
            if not len(cached["cells"]):
                return None
        value = self._exclude_existing_coverage(cached["value"], placements)
        coarse = self._coarse_wall_value(value, cached["shape"])
        gains = cv2.filter2D(coarse, cv2.CV_32F, cached["kernel"],
                             borderType=cv2.BORDER_CONSTANT)[
            cached["cells"][:, 0], cached["cells"][:, 1]]
        valid = np.isfinite(gains) & (gains > float(minimum_gain))
        route_distance = None
        if travel_distances is not None:
            field = np.asarray(travel_distances, dtype=float)
            if field.shape != tuple(cached['shape']):
                raise ValueError('Travel distance field must match navigation shape')
            route_distance = field[cached['cells'][:, 0], cached['cells'][:, 1]]
            valid &= np.isfinite(route_distance) & (route_distance >= 0)
            if max_travel_distance is not None:
                valid &= route_distance <= max(0., float(max_travel_distance))
            route_distance = np.where(np.isfinite(route_distance), route_distance, 0.)
        elif max_travel_distance is not None:
            raise ValueError('A route distance field is required for a travel budget')
        for point in placements:
            x, y = float(point[0]), float(point[1])
            valid &= ((cached['fine_cols'] - (x + self.width / 2)) ** 2
                      + (cached['fine_rows'] - (self.height / 2 - y)) ** 2
                      >= self.MIN_SITE_SEPARATION ** 2)
        # Rejected destinations exclude candidates but are not fictitious blasts.
        for point in excluded:
            x, y = float(point[0]), float(point[1])
            valid &= ((cached['fine_cols'] - (x + self.width / 2)) ** 2
                      + (cached['fine_rows'] - (self.height / 2 - y)) ** 2
                      >= self.MIN_SITE_SEPARATION ** 2)
        access = cached.get('blue_model')
        if sun is not None and nav_grid is not None:
            # The hub may move even when the navigation grid does not.
            access = self._blue_access(nav_grid, sun)
            cached['blue_model'] = access
        blue = None
        if access is not None:
            blue, _ = self._blue_site_value(
                access, cached['cells'][:, 0], cached['cells'][:, 1])
            blue = self._marginal_blue_difficulty(
                blue, cached['cells'], cached['nav_grid'],
                [(x + self.width / 2., self.height / 2. - y)
                 for x, y in placements])
        gains, valid = self._refine_gains(value, gains, valid,
                                         cached["fine_cols"], cached["fine_rows"],
                                         blue, cached.get('wall_target'),
                                         cached.get('bomb_count', 1))
        valid &= gains > float(minimum_gain)
        if not np.any(valid):
            return None
        utility = self._joint_utility(gains, valid, blue,
                                      cached.get('wall_target'),
                                      cached.get('bomb_count', 1))
        distance = np.zeros(len(utility), dtype=np.float64)
        if from_point is not None:
            try:
                px, py = map(float, from_point)
            except (TypeError, ValueError):
                px = py = None
            if px is not None and math.isfinite(px) and math.isfinite(py):
                distance = (route_distance if route_distance is not None else
                            np.hypot(cached['fine_cols'] - (px + self.width / 2),
                                     cached['fine_rows'] - (self.height / 2 - py)))
                # Prefer travel efficiency rather than closest-at-any-cost.
                # Physical diagonal scales the extra flight to arena size.
                travel_scale = math.hypot(self.width, self.height)
                utility = utility / (1.0 + distance / travel_scale)
        elif route_distance is not None:
            utility = utility / (1.0 + route_distance / math.hypot(self.width, self.height))
        order = np.argsort(utility)[::-1]
        for index in order:
            index = int(index)
            if not valid[index]:
                break
            return (-1, float(cached['fine_cols'][index]) - self.width / 2.0,
                    self.height / 2.0 - float(cached['fine_rows'][index]),
                    float(gains[index]), -1, True)
        return None

    def _packet(self, source, step, epoch, sites, primary_count,
                wall_value_total, predicted_covered, member_mask=None):
        canonical = repr((int(source), int(step), int(epoch), member_mask,
                          tuple((record[0], round(record[1], 2), round(record[2], 2),
                                 round(record[3], 3), record[4], record[5])
                                for record in sites))).encode("utf8")
        digest = hashlib.blake2b(canonical, digest_size=8).hexdigest()
        return {"protocol": self.PROTOCOL, "source": int(source), "step": int(step),
                "epoch": int(epoch), "digest": digest, "sites": tuple(sites),
                "primary_count": int(primary_count),
                "wall_value_total": float(wall_value_total),
                "predicted_covered": float(predicted_covered),
                **({"member_mask": int(member_mask)} if member_mask is not None else {})}

    def validate_plan(self, packet):
        try:
            if (not isinstance(packet, dict) or packet.get("protocol") != self.PROTOCOL
                    or type(packet.get("source")) is not int
                    or not 0 <= packet["source"] < self.team_size
                    or type(packet.get("step")) is not int or packet["step"] < 0
                    or type(packet.get("epoch")) is not int or packet["epoch"] < 0
                    or not isinstance(packet.get("digest"), str)
                    or type(packet.get("sites")) is not tuple
                    or len(packet["sites"]) > self.MAX_SITES):
                raise ValueError
            mask = packet.get("member_mask")
            if mask is not None and (type(mask) is not int
                    or not 0 < mask < (1 << self.team_size)
                    or not (mask & (1 << packet["source"]))):
                raise ValueError
            for expected_index, record in enumerate(packet["sites"]):
                if not isinstance(record, tuple) or len(record) != 6:
                    raise ValueError
                index, x, y, gain, owner, primary = record
                if (type(index) is not int or index != expected_index
                        or not all(math.isfinite(float(v)) for v in (x, y, gain))
                        or type(owner) is not int or not 0 <= owner < self.team_size
                        or type(primary) is not bool):
                    raise ValueError
                if (primary and mask is not None and not (mask & (1 << owner))):
                    raise ValueError
                if not (-self.width / 2 <= float(x) <= self.width / 2
                        and -self.height / 2 <= float(y) <= self.height / 2
                        and float(gain) >= 0):
                    raise ValueError
            return True
        except (TypeError, ValueError, KeyError, OverflowError):
            self.stats["rejected_packets"] += 1
            return False

    @staticmethod
    def placement_list(peer_states, local_positions=()):
        result = []
        for point in local_positions:
            try:
                result.append((float(point[0]), float(point[1])))
            except (TypeError, ValueError, IndexError, KeyError):
                pass
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            for point in state.get("placements", ()):
                try:
                    result.append((float(point[0]), float(point[1])))
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
        return result

    @classmethod
    def site_fulfilled(cls, record, placements, tolerance=None):
        tolerance = cls.SITE_FULFILLED_TOLERANCE if tolerance is None else tolerance
        x, y = float(record[1]), float(record[2])
        return any(math.hypot(x - px, y - py) <= tolerance for px, py in placements)

    def choose_site(self, packet, identifier, peer_states=(), local_positions=(), failed=()):
        if not self.validate_plan(packet):
            return None
        identifier = int(identifier)
        failed = set(int(value) for value in failed)
        placements = self.placement_list(peer_states, local_positions)
        sites = packet["sites"]
        # After independently issued partition plans meet, an in-flight bomb
        # belongs to its current carrier. Prefer the lower identifier when two
        # live carriers have coincident targets, before either wastes a bomb.
        # Successful placements are separately suppressed for all owners.
        claimed = []
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            other = state.get('identifier')
            if type(other) is not int or not 0 <= other < identifier:
                continue
            mission = state.get('bomb_mission')
            point = mission.get('position') if isinstance(mission, dict) else None
            try:
                px, py = float(point[0]), float(point[1])
                if math.isfinite(px) and math.isfinite(py):
                    claimed.append((px, py))
            except (IndexError, TypeError, ValueError, OverflowError):
                continue
        # Owned primary sites first, then owned backups, then any remaining backup.
        groups = (
            [r for r in sites if r[4] == identifier and r[5]],
            [r for r in sites if r[4] == identifier and not r[5]],
            # Group missions reserve backups for absent peers. Claiming a
            # different peer's reserve would create duplicate targets when
            # that peer receives the plan through a later contact.
            ([] if "member_mask" in packet else
             [r for r in sites if not r[5]]),
        )
        seen = set()
        for group in groups:
            for record in group:
                if record[0] in seen:
                    continue
                seen.add(record[0])
                if (record[0] in failed or self.site_fulfilled(record, placements)
                        or self.site_fulfilled(record, claimed)):
                    continue
                return record
        return None
