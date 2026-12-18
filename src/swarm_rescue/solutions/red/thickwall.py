# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Infer large solid rectangles from fused wall and free-space evidence.

Competition maps have connected free space and no inaccessible hollow rooms.
A verified closed rectangular outline therefore has full solid-wall planning
value. Incomplete outlines remain weighted hypotheses; none of these values
alter the measured map, navigation occupancy, or final submission.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class ThickWallCandidate:
    box: tuple[int, int, int, int]  # image pixels: left, top, right, bottom
    confidence: float
    sides: tuple[float, float, float, float]  # top, bottom, left, right

    @property
    def area(self):
        left, top, right, bottom = self.box
        return (right - left) * (bottom - top)


class ThickWallInference:
    """Infer early rectangles and select informative *existing* frontier goals."""

    MIN_SIDE = 80              # small rect walls do not justify a detour
    MAX_SIDE = 320
    MAX_ASPECT = 3.5
    MIN_ARM = 64               # directional surface evidence in pixels
    EDGE_TOLERANCE = 12
    RIM_PAD = 9
    FREE_INTERIOR_LIMIT = .06
    # Incomplete geometries are speculative; a closed ring is solid under the
    # competition's connected-free-space / no-hollow-room map rules.
    TWO_SIDE_PRIOR = .30
    THREE_SIDE_PRIOR = .65
    CLOSED_PRIOR = 1.0
    MAX_CANDIDATES = 12
    PROBE_NEAR_EDGE = 92.0
    PROBE_MAX_TRAVEL = 220.0
    # Cross-map, held-out-of-Map08 *edge* calibration.  Each rectangular box
    # contributes 2 horizontal and 2 vertical visible edges; counting a box
    # only once would under-estimate the probability for a visible segment.
    # 40 eligible long box edges vs 272 eligible thin-wall segments (80-320px).
    # These are fixed calibration parameters, NEVER a runtime map-file lookup.
    SINGLE_EDGE_PRIOR = 40.0 / (40.0 + 272.0)
    # The corresponding other-side lengths.  Repetitions encode the empirical
    # depth distribution; no particular rectangle depth is assumed.
    SINGLE_EDGE_DEPTHS = (
        43,43,44,44,48,48,50,50,
        138,138,138,138,140,140,
        155,155,155,155,
        163,163,163,163,164,164,
        228,228,228,228,230,230,
        239,239,241,241,241,241,
        265,265,266,266,
    )
    SINGLE_EDGE_MIN_RUN = 80

    def __init__(self, size, resolution, support_threshold):
        self.width, self.height = map(int, size)
        self.resolution = int(resolution)
        self.threshold = float(support_threshold)
        self.candidates = ()

    def navigation_grid(self, blue_grid):
        """Sample the actual inflated blue A* mask on the fine-map cell lattice."""
        r = self.resolution
        rows, cols = math.ceil(self.height / r), math.ceil(self.width / r)
        rr, cc = np.indices((rows, cols))
        x = np.minimum(cc * r + r / 2, self.width - 1)
        y = np.minimum(rr * r + r / 2, self.height - 1)
        bc = np.clip((x / blue_grid.cell).astype(int), 0, blue_grid.shape[1] - 1)
        br = np.clip(((self.height - y) / blue_grid.cell).astype(int),
                     0, blue_grid.shape[0] - 1)
        blocked = blue_grid.blocked(False)[br, bc]
        known = blue_grid.seen[br, bc] > 0
        nav = np.full((rows, cols), -1, np.int8)
        nav[known & ~blocked] = 0
        nav[blocked] = 1
        return nav

    @staticmethod
    def _segments(mask, horizontal, min_length):
        kernel = ((1, min_length) if horizontal else (min_length, 1))
        strokes = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(strokes, 8)
        segments = []
        for col, row, width, height, area in stats[1:]:
            if (width if horizontal else height) < min_length:
                continue
            segments.append((int(col), int(row), int(col + width), int(row + height)))
        return segments

    def _sides(self, expanded, box):
        left, top, right, bottom = box
        return (float(np.mean(expanded[top, left:right])),
                float(np.mean(expanded[bottom - 1, left:right])),
                float(np.mean(expanded[top:bottom, left])),
                float(np.mean(expanded[top:bottom, right - 1])))

    def _free_fraction(self, nav, box):
        left, top, right, bottom = box
        pad = self.RIM_PAD + 6
        r = self.resolution
        interior = nav[(top + pad) // r:(bottom - pad) // r,
                       (left + pad) // r:(right - pad) // r]
        return float(np.mean(interior == 0))

    def _accept(self, box, expanded, nav, candidates, closed=False):
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        if (min(width, height) < self.MIN_SIDE or
                max(width, height) > self.MAX_SIDE or
                max(width, height) > self.MAX_ASPECT * min(width, height) or
                left < 16 or top < 16 or
                right > self.width - 16 or bottom > self.height - 16):
            return
        if self._free_fraction(nav, box) > self.FREE_INTERIOR_LIMIT:
            return
        sides = self._sides(expanded, box)
        mapped = sum(value >= .55 for value in sides)
        if mapped < 2:
            return
        confidence = (self.CLOSED_PRIOR if closed or mapped == 4 else
                      self.THREE_SIDE_PRIOR if mapped == 3 else self.TWO_SIDE_PRIOR)
        candidate = ThickWallCandidate(box, confidence, sides)
        for index, other in enumerate(candidates):
            a, b = candidate.box, other.box
            intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
                            * max(0, min(a[3], b[3]) - max(a[1], b[1])))
            union = candidate.area + other.area - intersection
            if intersection / union >= .55:
                if candidate.confidence * candidate.area > other.confidence * other.area:
                    candidates[index] = candidate
                return
        candidates.append(candidate)

    def infer(self, wall_support, nav_grid):
        """Fit L-shaped surfaces and closed cores; reject observed free interiors."""
        binary = (np.asarray(wall_support) >= self.threshold).astype(np.uint8)
        if not np.any(binary):
            self.candidates = ()
            return self.candidates
        nav = np.asarray(nav_grid)
        # The physical stroke occupies roughly one 8-px cell; area sampling
        # preserves it without connecting disconnected walls via max pooling.
        r = self.resolution
        rows, cols = math.ceil(self.height / r), math.ceil(self.width / r)
        coarse = cv2.resize(binary.astype(np.float32), (cols, rows),
                            interpolation=cv2.INTER_AREA)
        coarse = (coarse >= .24).astype(np.uint8)
        arm_cells = math.ceil(self.MIN_ARM / r)
        horizontal = self._segments(coarse, True, arm_cells)
        vertical = self._segments(coarse, False, arm_cells)
        expanded = cv2.dilate(binary, np.ones((2 * self.EDGE_TOLERANCE + 1,) * 2,
                                                 np.uint8))
        candidates = []

        # A perpendicular pair fixes an early, low-confidence rectangle. The
        # intersection must be close to an endpoint of BOTH strokes (an L,
        # not a T or cross). Longer, unfinished walls may extend the box later.
        endpoint_gap = math.ceil(self.EDGE_TOLERANCE / r)
        for hx0, hy0, hx1, hy1 in horizontal:
            for vx0, vy0, vx1, vy1 in vertical:
                cx, cy = (vx0 + vx1) / 2, (hy0 + hy1) / 2
                if not (hx0 - endpoint_gap <= cx <= hx1 + endpoint_gap and
                        vy0 - endpoint_gap <= cy <= vy1 + endpoint_gap):
                    continue
                if (min(abs(cx - hx0), abs(cx - hx1)) > endpoint_gap or
                        min(abs(cy - vy0), abs(cy - vy1)) > endpoint_gap):
                    continue
                box = (max(0, int(min(hx0, cx) * r)),
                       max(0, int(min(vy0, cy) * r)),
                       min(self.width, int(max(hx1, cx) * r)),
                       min(self.height, int(max(vy1, cy) * r)))
                self._accept(box, expanded, nav, candidates)

        # Under the competition's connected-space rule, a complete rectangular
        # ring encloses solid wall. The inferred core is still planning-only.
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                  np.ones((5, 5), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(1 - closed, 8)
        for left, top, width, height, area in stats[1:]:
            if area / (width * height) >= .75:
                box = (max(0, int(left) - 5), max(0, int(top) - 5),
                       min(self.width, int(left + width) + 5),
                       min(self.height, int(top + height) + 5))
                self._accept(box, expanded, nav, candidates, closed=True)

        candidates.sort(key=lambda c: c.confidence * c.area, reverse=True)
        self.candidates = tuple(candidates[:self.MAX_CANDIDATES])
        return self.candidates

    def single_edge_prior(self, wall_support, nav_grid):
        """Expected occupancy behind a single visible long edge.

        Two possible interior directions and empirical depth hypotheses are
        marginalized. Known free *interiors* reject a hypothesis. This cannot
        conclude that one edge is a box, and it must not update the real map.
        """
        binary = (np.asarray(wall_support) >= self.threshold).astype(np.uint8)
        expected = np.zeros(binary.shape, dtype=np.float32)
        if not binary.any():
            self.single_edge_count = 0
            return expected
        r = self.resolution
        nh, nw = math.ceil(self.height / r), math.ceil(self.width / r)
        small = cv2.resize(binary.astype(np.float32), (nw, nh),
                           interpolation=cv2.INTER_AREA)
        small = (small >= .24).astype(np.uint8)
        nav = np.asarray(nav_grid)
        # Use the physical-world scale to screen out small sensor fragments and
        # very long arena dividers, not a generic component-area cutoff.
        minimum = math.ceil(self.SINGLE_EDGE_MIN_RUN / r)
        horizontals = self._segments(small, True, minimum)
        verticals = self._segments(small, False, minimum)
        arms = ((True, horizontals), (False, verticals))
        count = 0
        for horizontal, segments in arms:
            for x0, y0, x1, y1 in segments:
                left, top, right, bottom = (x0*r, y0*r,
                                             min(x1*r, self.width),
                                             min(y1*r, self.height))
                length = right-left if horizontal else bottom-top
                if length < self.SINGLE_EDGE_MIN_RUN or length > self.MAX_SIDE:
                    continue
                # Exclude arena frame and full supported L/rect edges, whose
                # geometric candidates already carry stronger evidence.
                if (left < 16 or top < 16 or
                        right > self.width - 16 or bottom > self.height - 16):
                    continue
                # This is only for a *single* unpaired edge. If there is an
                # observed perpendicular arm at either endpoint, the ordinary
                # L/rectangle hypothesis owns it. In particular, a closed
                # spurious ring contradicted by free space must not reappear
                # as four independent speculative single edges.
                endpoints = (((left,top),(right,top)) if horizontal
                             else ((left,top),(left,bottom)))
                other_arms = verticals if horizontal else horizontals
                def has_perpendicular_join():
                    for ex, ey in endpoints:
                        for ax0, ay0, ax1, ay1 in other_arms:
                            if horizontal:
                                on_line = abs(ex / r - (ax0+ax1)/2) <= self.EDGE_TOLERANCE/r + 1
                                on_segment = ay0-1 <= ey/r <= ay1+1
                            else:
                                on_line = abs(ey / r - (ay0+ay1)/2) <= self.EDGE_TOLERANCE/r + 1
                                on_segment = ax0-1 <= ex/r <= ax1+1
                            if on_line and on_segment:
                                return True
                    return False

                if has_perpendicular_join():
                    continue
                midpoint = ((left+right)*.5, (top+bottom)*.5)
                if any((other.box[0]-12 <= midpoint[0] <= other.box[2]+12
                        and other.box[1]-12 <= midpoint[1] <= other.box[3]+12)
                       for other in self.candidates):
                    continue
                hypotheses = np.zeros_like(expected)
                accepted = 0
                for sign in (-1, 1):
                    for depth in self.SINGLE_EDGE_DEPTHS:
                        if horizontal:
                            anchor = (top + bottom) // 2
                            y0p = anchor if sign > 0 else anchor-depth
                            y1p = anchor+depth if sign > 0 else anchor
                            x0p, x1p = left, right
                        else:
                            anchor = (left + right) // 2
                            x0p = anchor if sign > 0 else anchor-depth
                            x1p = anchor+depth if sign > 0 else anchor
                            y0p, y1p = top, bottom
                        if (x0p < 16 or y0p < 16 or x1p > self.width - 16
                                or y1p > self.height - 16):
                            continue
                        # Use a core with a 9px observed-wall rim excluded. Free
                        # evidence anywhere there is incompatible with solidity.
                        pad = self.RIM_PAD + r
                        xa, xb = (x0p+pad)//r, (x1p-pad)//r
                        ya, yb = (y0p+pad)//r, (y1p-pad)//r
                        if xb <= xa or yb <= ya:
                            continue
                        patch = nav[ya:yb, xa:xb]
                        if patch.size == 0 or np.any(patch == 0):
                            continue
                        hypotheses[y0p:y1p, x0p:x1p] += 1
                        accepted += 1
                # Unaccepted hypotheses were contradicted, not redistributed.
                # So a segment with only one feasible side is not assigned
                # twice as much mass as two equally plausible directions.
                if accepted:
                    count += 1
                    per_hypothesis = self.SINGLE_EDGE_PRIOR / (2 * len(self.SINGLE_EDGE_DEPTHS))
                    probability = np.minimum(hypotheses * per_hypothesis, 1.0)
                    expected += (1.0 - expected) * probability
        self.single_edge_count = count
        # Directly traversed coarse free cells are authoritative negatives.
        free_pixels = cv2.resize((nav == 0).astype(np.uint8),
                                 (self.width, self.height),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
        expected[free_pixels] = 0
        return expected

    def wall_prior(self, wall_support, nav_grid):
        """Soft interior value; *never* write to lidar, A* or submission maps."""
        value = np.zeros((self.height, self.width), dtype=np.float32)
        self.infer(wall_support, nav_grid)
        for candidate in self.candidates:
            left, top, right, bottom = candidate.box
            pad = self.RIM_PAD
            core = value[top + pad:bottom - pad, left + pad:right - pad]
            np.maximum(core, candidate.confidence, out=core)
            # Known, navigable interior is direct evidence against a solid wall.
            # Exclude it even if its fraction was too small to reject the box.
            r = self.resolution
            rows = np.arange(top + pad, bottom - pad) // r
            cols = np.arange(left + pad, right - pad) // r
            core[np.asarray(nav_grid)[np.ix_(rows, cols)] == 0] = 0
        weak = self.single_edge_prior(wall_support, nav_grid)
        # Probability union of independent hypotheses, not addition of wall
        # pixel count. Incomplete single edges must never override a verified
        # closed rectangular core.
        value += (1.0 - value) * weak
        return value

    def prefer_frontier(self, frontiers, position):
        """Bias an existing safe frontier toward an unexplored valuable wall face.

        No orbit, A* to an inferred interior, extra mission or ownership gossip.
        Only the already selected top frontiers compete, so normal exploration
        remains the authority and the added travel cost stays small.
        """
        position = np.asarray(position, dtype=float)
        direct_distance = float(np.linalg.norm(np.asarray(frontiers[0]) - position))
        for candidate in self.candidates:
            if candidate.area * candidate.confidence < 3000:
                continue
            left, top, right, bottom = candidate.box
            edges = (((left + right) / 2, top, 0, -1),
                     ((left + right) / 2, bottom, 0, 1),
                     (left, (top + bottom) / 2, -1, 0),
                     (right, (top + bottom) / 2, 1, 0))
            for index, (cx, cy, dx, dy) in enumerate(edges):
                if candidate.sides[index] >= .55:
                    continue
                # The expected observation point lies OUTSIDE the rectangle.
                target = np.array((cx + dx * 46 - self.width / 2,
                                   self.height / 2 - (cy + dy * 46)))
                if np.linalg.norm(target - position) > self.PROBE_MAX_TRAVEL:
                    continue
                for goal in frontiers[:10]:
                    goal = np.asarray(goal, dtype=float)
                    if np.linalg.norm(goal - position) > min(
                            self.PROBE_MAX_TRAVEL, direct_distance + 80):
                        continue
                    px, py = goal[0] + self.width / 2, self.height / 2 - goal[1]
                    if (left - 18 < px < right + 18 and
                            top - 18 < py < bottom + 18):
                        continue
                    if np.linalg.norm(goal - target) <= self.PROBE_NEAR_EDGE:
                        return goal
        return None
