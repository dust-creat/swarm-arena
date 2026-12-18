# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Submission-only map prior and distributed submitter election.

The arena dimensions are public to red drones and every shipped competition map
uses ``ClosedPlayground``'s 6 px frame.  This module only uses public/local map
state plus information exchanged through the normal communicator.
"""

from numbers import Integral, Real

import numpy as np


CLOSED_PLAYGROUND_BORDER_THICKNESS = 6


def closed_playground_boundary_mask(shape, thickness=CLOSED_PLAYGROUND_BORDER_THICKNESS):
    """Return the exact raster footprint of the known arena frame.

    ``ClosedPlayground`` positions a wall of physical thickness ``t`` with its
    outer face on the world boundary.  The official scorer rasterizes the wall
    polygons with rounded integer coordinates. For the even 6 px competition
    frame, top/left cover pixels 0..6 while bottom/right cover the last 6 pixels.
    """
    if len(shape) != 2:
        raise ValueError("boundary mask shape must be two-dimensional")
    if type(thickness) is not int or thickness <= 0:
        raise ValueError("boundary thickness must be a positive integer")
    h, w = map(int, shape)
    if h < thickness or w < thickness:
        raise ValueError("grid is smaller than the known boundary")

    mask = np.zeros((h, w), dtype=bool)
    leading = min(thickness + (1 if thickness % 2 == 0 else 0), h, w)
    trailing = min(thickness, h, w)
    mask[:leading, :] = True
    mask[-trailing:, :] = True
    mask[:, :leading] = True
    mask[:, -trailing:] = True
    return mask


def add_closed_playground_boundary(grid, thickness=CLOSED_PLAYGROUND_BORDER_THICKNESS):
    """Return a binary submission grid with the known arena frame filled in."""
    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError("submission grid must be a 2D matrix")
    result = (arr != 0).astype(np.uint8, copy=True)
    result[closed_playground_boundary_mask(arr.shape, thickness)] = 1
    return result


def shrink_submission_walls(grid):
    """Shrink the final interior wall mask by two pixels on each side.

    The red mapper intentionally accumulates a 9 px OpenCV support stroke
    (11 raster pixels on an axis-aligned line) for robust evidence fusion.
    Navigation and map fusion keep that representation unchanged; only the
    final binary submission is eroded by two pixels per side, yielding a nominal
    7 px wall band for ordinary mapped walls.  The known
    playground boundary is added afterwards by the caller and is therefore not
    altered here.
    """
    arr = (np.asarray(grid) != 0).astype(np.uint8)
    if arr.ndim != 2:
        raise ValueError("submission grid must be a 2D matrix")
    if not arr.any():
        return arr.copy()

    import cv2
    return cv2.erode(arr, np.ones((3, 3), np.uint8), iterations=2,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def refine_overthick_wall_bands(grid, deep_radius=12.0, halo_radius=13, erosion_radius=1):
    """Conservatively trim only abnormally thick predicted wall bands.

    Standard competition line walls are 6 px thick.  A fused band must therefore
    contain a very deep core (distance >= ``deep_radius`` from free space) before
    this pass touches it.  Around such a core we peel only ``erosion_radius``
    pixel from the binary prediction.  Thin/normal walls are left byte-for-byte
    unchanged.  The known arena frame is added *after* this function by the
    caller, so boundary recall cannot be lost here.

    This is deliberately much more conservative than whole-map erosion: its job
    is to reduce multi-drone localization halos, not to skeletonize every wall.
    """
    arr = (np.asarray(grid) != 0).astype(np.uint8)
    if arr.ndim != 2:
        raise ValueError("submission grid must be a 2D matrix")
    if deep_radius <= 0 or type(halo_radius) is not int or halo_radius < 0:
        raise ValueError("invalid thick-band refinement geometry")
    if type(erosion_radius) is not int or erosion_radius < 1:
        raise ValueError("erosion_radius must be a positive integer")
    if not arr.any():
        return arr.copy()

    # Import locally: submission.py otherwise stays lightweight for election-only
    # unit tests and cv2 is already a simulator dependency.
    import cv2

    depth = cv2.distanceTransform(arr, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    deep_core = (depth >= float(deep_radius)).astype(np.uint8)
    if not deep_core.any():
        return arr.copy()

    halo_size = 2 * halo_radius + 1
    halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_size, halo_size))
    thick_zone = cv2.dilate(deep_core, halo_kernel).astype(bool)

    erode_size = 2 * erosion_radius + 1
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
    peeled = cv2.erode(arr, erode_kernel, iterations=1, borderType=cv2.BORDER_REPLICATE)
    result = arr.copy()
    result[thick_zone] = peeled[thick_zone]
    return result



def refine_long_linear_wall_bands(grid, support, target_width=9,
                                  min_length=80, deep_radius=6.5,
                                  max_shift=12, return_stats=False):
    """Conservatively re-center long, over-thick straight wall bands.

    The fused confidence field is used to locate a stable ridge inside each
    long thick band.  Unlike an erosion/reconstruction pass, this function
    never clears high-confidence evidence: only low-confidence pixels outside
    the target-width ridge are eligible for removal.  A thin center line is
    added only through gaps adjacent to already predicted pixels.

    No map JSON, ground-truth wall list or simulator internals are used. Short
    or block-like regions are rejected geometrically, so rect-wall obstacles
    are left as observed.
    """
    arr = (np.asarray(grid) != 0).astype(np.uint8)
    confidence = np.asarray(support, dtype=np.float32)
    if arr.ndim != 2 or confidence.shape != arr.shape:
        raise ValueError("grid/support must be same-shape 2D matrices")
    if (type(target_width) is not int or not 7 <= target_width <= 12
            or type(min_length) is not int or min_length < 40
            or deep_radius <= 0 or type(max_shift) is not int or max_shift < 0):
        raise ValueError("invalid linear wall refinement parameters")
    stats = {"detected_segments": 0, "refined_segments": 0,
             "removed_pixels": 0, "added_pixels": 0,
             "max_abs_shift": 0.0, "max_abs_recentering": 0.0,
             "skipped_low_contrast": 0, "skipped_centered": 0}
    if not arr.any():
        return (arr.copy(), stats) if return_stats else arr.copy()

    import cv2

    depth = cv2.distanceTransform(arr, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    deep = (depth >= float(deep_radius)).astype(np.uint8) * 255
    if not np.any(deep):
        return (arr.copy(), stats) if return_stats else arr.copy()

    lines = cv2.HoughLinesP(deep, 1, np.pi / 180, threshold=40,
                            minLineLength=min_length, maxLineGap=10)
    if lines is None:
        return (arr.copy(), stats) if return_stats else arr.copy()

    # OpenCV has returned both (N, 1, 4) and (N, 4) for HoughLinesP
    # across supported builds. Normalize instead of assuming one ABI shape.
    line_array = np.asarray(lines)
    if line_array.size == 0 or line_array.size % 4 != 0:
        return (arr.copy(), stats) if return_stats else arr.copy()
    line_array = line_array.reshape(-1, 4)

    raw_lines = []
    for line in line_array:
        x1, y1, x2, y2 = (float(v) for v in line)
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length >= min_length:
            theta = float(np.arctan2(y2 - y1, x2 - x1) % np.pi)
            raw_lines.append((length, x1, y1, x2, y2, theta))
    raw_lines.sort(reverse=True)
    stats["detected_segments"] = len(raw_lines)

    # Collapse neighboring Hough chords from the same thick strip.
    accepted = []
    for candidate in raw_lines:
        length, x1, y1, x2, y2, theta = candidate
        ux, uy = np.cos(theta), np.sin(theta)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        duplicate = False
        for other in accepted:
            olen, ox1, oy1, ox2, oy2, otheta = other
            angle = min(abs(theta - otheta), np.pi - abs(theta - otheta))
            if angle > np.deg2rad(8):
                continue
            omx, omy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
            perp = abs((mx - omx) * (-uy) + (my - omy) * ux)
            along = abs((mx - omx) * ux + (my - omy) * uy)
            if perp <= 18 and along <= (length + olen) / 2:
                duplicate = True
                break
        if not duplicate:
            accepted.append(candidate)
        if len(accepted) >= 48:
            break

    # Protect crossings of independent long segments.
    protect = np.zeros_like(arr, np.uint8)
    for i, first in enumerate(accepted):
        _, ax, ay, bx, by, at = first
        a = np.array([ax, ay], dtype=float)
        r = np.array([bx - ax, by - ay], dtype=float)
        for second in accepted[i + 1:]:
            _, cx, cy, dx, dy, bt = second
            angle = min(abs(at - bt), np.pi - abs(at - bt))
            if angle < np.deg2rad(18):
                continue
            c = np.array([cx, cy], dtype=float)
            q = np.array([dx - cx, dy - cy], dtype=float)
            cross = r[0] * q[1] - r[1] * q[0]
            if abs(cross) < 1e-6:
                continue
            ca = c - a
            t = (ca[0] * q[1] - ca[1] * q[0]) / cross
            u = (ca[0] * r[1] - ca[1] * r[0]) / cross
            if -0.05 <= t <= 1.05 and -0.05 <= u <= 1.05:
                point = a + t * r
                cv2.circle(protect, tuple(np.rint(point).astype(int)),
                           max(8, target_width), 1, -1)
    protect = protect.astype(bool)

    h, w = arr.shape
    offsets = np.arange(-24, 25, dtype=float)
    shifts = np.arange(-max_shift, max_shift + 1, dtype=float)
    half = target_width // 2
    remove_union = np.zeros_like(arr, bool)
    add_union = np.zeros_like(arr, bool)

    for length, x1, y1, x2, y2, theta in accepted:
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        px, py = -uy, ux
        margin = min(14.0, max(6.0, length * 0.09))
        usable = length - 2 * margin
        if usable < min_length * 0.65:
            continue
        count = max(28, int(usable // 2) + 1)
        tvals = np.linspace(margin, length - margin, count)
        base_x = x1 + ux * tvals
        base_y = y1 + uy * tvals

        def sampled(field, cross_offsets):
            xs = np.rint(base_x[:, None] + px * cross_offsets[None, :]).astype(int)
            ys = np.rint(base_y[:, None] + py * cross_offsets[None, :]).astype(int)
            inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            values = np.zeros(xs.shape, dtype=np.float32)
            values[inside] = field[ys[inside], xs[inside]]
            return values

        occupancy = sampled(arr, offsets).mean(axis=0)
        active = np.flatnonzero(occupancy >= 0.50)
        if not len(active):
            continue
        groups = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
        group = max(groups, key=len)
        band_min = float(offsets[group[0]])
        band_max = float(offsets[group[-1]])
        band_width = int(band_max - band_min + 1)
        band_center = 0.5 * (band_min + band_max)
        if band_width < 14:
            continue
        if band_width > min(38, max(20, int(usable * 0.30))):
            continue

        scores = []
        for shift in shifts:
            cross = shift + np.arange(-half, half + 1, dtype=float)
            strip = sampled(confidence, cross).sum(axis=1)
            scores.append(float(np.median(strip) + 0.15 * np.mean(strip)))
        best_shift = float(shifts[int(np.argmax(scores))])
        stats["max_abs_shift"] = max(stats["max_abs_shift"], abs(best_shift))
        recentering = best_shift - band_center
        stats["max_abs_recentering"] = max(
            stats["max_abs_recentering"], abs(recentering))
        # If confidence agrees with the binary band's current center, there is
        # no evidence that one side is merely a localization halo. Do nothing.
        if abs(recentering) < 3.0:
            stats["skipped_centered"] += 1
            continue

        center_cross = best_shift + np.arange(-half, half + 1, dtype=float)
        center_values = sampled(confidence, center_cross)
        positive_center = center_values[center_values > 0]
        if not len(positive_center):
            continue
        center_strength = float(np.median(positive_center))

        outer_offsets = offsets[(offsets < best_shift - half - 2)
                                | (offsets > best_shift + half + 2)]
        outer_values = sampled(confidence, outer_offsets) if len(outer_offsets) else np.empty(0)
        positive_outer = outer_values[outer_values > 0]
        outer_strength = float(np.median(positive_outer)) if len(positive_outer) else 0.0
        # No confident ridge -> no destructive action.
        if center_strength < 3.5 or center_strength < 1.25 * max(outer_strength, 1e-6):
            stats["skipped_low_contrast"] += 1
            continue

        start_base = np.array([x1 + ux * margin, y1 + uy * margin], dtype=float)
        end_base = np.array([x2 - ux * margin, y2 - uy * margin], dtype=float)

        sx1 = x1 + px * best_shift + ux * margin
        sy1 = y1 + py * best_shift + uy * margin
        sx2 = x2 + px * best_shift - ux * margin
        sy2 = y2 + py * best_shift - uy * margin
        ridge = np.zeros_like(arr, np.uint8)
        cv2.line(ridge, (int(round(sx1)), int(round(sy1))),
                 (int(round(sx2)), int(round(sy2))), 1, target_width, cv2.LINE_8)
        ridge_mask = ridge.astype(bool)

        # Only prune the side opposite the confidence ridge shift. If the ridge
        # moves left, for example, only the right-hand low-confidence halo is
        # eligible. The ridge side is preserved even when it is thick.
        if recentering < 0:
            near_offset, far_offset = best_shift + half + 1, min(24.0, band_max + 3)
        else:
            near_offset, far_offset = best_shift - half - 1, max(-24.0, band_min - 3)
        side = np.zeros_like(arr, np.uint8)
        pvec = np.array([px, py], dtype=float)
        polygon = np.vstack((start_base + pvec * near_offset,
                             end_base + pvec * near_offset,
                             end_base + pvec * far_offset,
                             start_base + pvec * far_offset))
        cv2.fillConvexPoly(side, np.rint(polygon).astype(np.int32), 1)

        # Relative-to-ridge threshold: delete only weak halo evidence. The
        # absolute floor stays above the 2.5 binary threshold, so evidence only
        # barely strong enough to enter the map is the first to be trimmed.
        weak_limit = max(3.1, 0.48 * center_strength)
        removable = (side.astype(bool) & (arr > 0) & ~ridge_mask
                     & ~protect & (confidence < weak_limit))
        remove_union |= removable

        # Repaint the ridge only across tiny holes adjacent to the existing
        # prediction; do not invent a long line through unobserved space.
        near_old = cv2.dilate(arr, np.ones((5, 5), np.uint8)).astype(bool)
        add_union |= ridge_mask & near_old
        stats["refined_segments"] += 1

    result = arr.copy()
    actual_remove = remove_union & ~add_union
    result[actual_remove] = 0
    actual_add = add_union & (result == 0)
    result[actual_add] = 1
    stats["removed_pixels"] = int(np.count_nonzero(actual_remove))
    stats["added_pixels"] = int(np.count_nonzero(actual_add))
    return (result, stats) if return_stats else result


class SubmissionElection:
    """Gossip recent per-drone map-completeness scores and choose one submitter.

    Records are forwarded through the existing red-team messages, so this does
    not use process-global state or simulator internals.  The winner is the map
    with the highest fused observed coverage; completeness/tile counts break
    near ties, then local coverage, then the lower identifier for determinism.
    """

    MAX_AGE = 48
    MAX_RECORDS = 32
    COVERAGE_SCALE = 1_000_000
    EARLY_FINISH_COVERAGE_GAP = 0.05  # 5 percentage points across fleet

    def __init__(self, identifier, team_size):
        if (type(identifier) is not int or type(team_size) is not int
                or not 1 <= team_size <= self.MAX_RECORDS
                or not 0 <= identifier < team_size):
            raise ValueError("invalid submission election identity")
        self.identifier = identifier
        self.team_size = team_size
        self._records = {}

    @classmethod
    def _coverage_int(cls, value):
        if not isinstance(value, Real) or isinstance(value, bool):
            raise ValueError("coverage must be numeric")
        value = float(value)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("coverage must lie in [0, 1]")
        return int(round(value * cls.COVERAGE_SCALE))

    @classmethod
    def _valid_record(cls, record, team_size):
        if not isinstance(record, tuple) or len(record) != 9:
            return None
        source, step, fleet_q, complete, terminal, source_tiles, pending, local_q, in_circle = record
        ints = (source, step, fleet_q, complete, terminal, source_tiles, pending, local_q, in_circle)
        if any(type(value) is not int for value in ints):
            return None
        if not 0 <= source < team_size or step < 0:
            return None
        if not 0 <= fleet_q <= cls.COVERAGE_SCALE or not 0 <= local_q <= cls.COVERAGE_SCALE:
            return None
        if not 0 <= complete <= team_size or not 0 <= terminal <= team_size:
            return None
        if source_tiles < 0 or pending < 0 or in_circle not in (0, 1):
            return None
        return record

    def observe_local(self, step, fleet_coverage, source_status, source_tiles,
                      pending_tiles, local_coverage, in_circle=False):
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        statuses = source_status if isinstance(source_status, (tuple, list)) else ()
        complete = sum(isinstance(status, dict) and status.get("complete") is True
                       for status in statuses[:self.MAX_RECORDS])
        terminal = sum(isinstance(status, dict) and status.get("terminal_complete") is True
                       for status in statuses[:self.MAX_RECORDS])
        if not isinstance(source_tiles, Integral) or isinstance(source_tiles, bool) or source_tiles < 0:
            source_tiles = 0
        if not isinstance(pending_tiles, Integral) or isinstance(pending_tiles, bool) or pending_tiles < 0:
            pending_tiles = 0
        record = (
            self.identifier,
            step,
            self._coverage_int(fleet_coverage),
            int(complete),
            int(terminal),
            int(source_tiles),
            int(pending_tiles),
            self._coverage_int(local_coverage),
            int(bool(in_circle)),
        )
        self._records[self.identifier] = record
        return record

    def receive(self, peer_states, step):
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        for state in list(peer_states)[:self.MAX_RECORDS]:
            if not isinstance(state, dict):
                continue
            records = state.get("submit_candidates", ())
            if not isinstance(records, (tuple, list)):
                continue
            for raw in records[:self.MAX_RECORDS]:
                record = self._valid_record(raw, self.team_size)
                if record is None:
                    continue
                source, stamp = record[0], record[1]
                if stamp > step or step - stamp > self.MAX_AGE:
                    continue
                previous = self._records.get(source)
                if previous is None or stamp > previous[1]:
                    self._records[source] = record
        self._drop_stale(step)

    def _drop_stale(self, step):
        stale = [source for source, record in self._records.items()
                 if record[1] > step or step - record[1] > self.MAX_AGE]
        for source in stale:
            del self._records[source]

    @staticmethod
    def _rank(record):
        source, _, fleet_q, complete, terminal, source_tiles, pending, local_q, _ = record
        return (fleet_q, terminal, complete, source_tiles, -pending, local_q, -source)

    def winner(self, step, require_all=True):
        self._drop_stale(step)
        if require_all and len(self._records) < self.team_size:
            return None
        if not self._records:
            return None
        return max(self._records.values(), key=self._rank)[0]

    def circle_winner(self, step):
        """Best fresh map from a completed drone inside the 195px finish circle.

        No minimum team size, number of observed map sources, or direct radio
        neighbor count is imposed. Eligible records are relayed as usual.
        """
        self._drop_stale(step)
        eligible = [record for record in self._records.values() if record[8] == 1]
        return max(eligible, key=self._rank)[0] if eligible else None

    def outside_winner(self, step, peer_states, local_bombs_done):
        """Outside the circle, require two fresh *direct* radio neighbors.

        Only completed neighbors that themselves report at least two direct
        links are candidates. Old relayed map records alone never grant this
        outside-circle early authorization.
        """
        if not local_bombs_done:
            return None
        self._drop_stale(step)
        local = self._records.get(self.identifier)
        if local is None or local[8] == 1:
            return None
        direct = {}
        for state in peer_states:
            if not isinstance(state, dict):
                continue
            identifier, stamp = state.get('identifier'), state.get('step')
            if (type(identifier) is int and 0 <= identifier < self.team_size
                    and identifier != self.identifier and type(stamp) is int
                    and step - 2 <= stamp <= step):
                direct[identifier] = state
        if len(direct) < 2:
            return None
        candidates = [local]
        for identifier, state in direct.items():
            if (state.get('inventory') == 0 and state.get('pending') is False
                    and state.get('submit_in_circle') is False
                    and type(state.get('submit_direct_peers')) is int
                    and state['submit_direct_peers'] >= 2
                    and identifier in self._records
                    and self._records[identifier][8] == 0):
                candidates.append(self._records[identifier])
        return max(candidates, key=self._rank)[0]

    def completed_fleet_winner(self, step):
        """Early finish after completed rendezvous and converged fused maps.

        Live mapping continues to have pending tiles even at the hard deadline;
        demanding terminal source completeness would never authorize an early
        submission. Recent fleet-wide coverage agreement is the usable signal.
        """
        self._drop_stale(step)
        if (len(self._records) != self.team_size
                or any(record[8] != 1 for record in self._records.values())):
            return None
        records = tuple(self._records.values())
        coverage = [record[2] for record in records]
        if max(coverage) - min(coverage) > round(
                self.EARLY_FINISH_COVERAGE_GAP * self.COVERAGE_SCALE):
            return None
        return max(records, key=self._rank)[0]

    def submission_choice(self, step, peer_states, local_bombs_done,
                          *, emergency_due, circle_priority_due,
                          outside_priority_due, finish_ready=False):
        """Submit after fleet rendezvous/map sync, or via the old deadline tiers."""
        if finish_ready:
            winner = self.completed_fleet_winner(step)
            if winner is not None:
                return winner, True, 'fleet_complete_synced'
        if circle_priority_due:
            winner = self.circle_winner(step)
            if winner is not None:
                return winner, True, 'finish_circle'
        if outside_priority_due:
            winner = self.outside_winner(step, peer_states, local_bombs_done)
            if winner is not None:
                return winner, True, 'outside_connected'
        if emergency_due:
            winner = self.winner(step, require_all=False)
            return winner, winner is not None, 'emergency'
        return None, False, 'waiting'

    def snapshot(self, step):
        self._drop_stale(step)
        return tuple(self._records[source] for source in sorted(self._records))

    def diagnostics(self, step):
        self._drop_stale(step)
        winner = self.winner(step, require_all=False)
        records = []
        for source in sorted(self._records):
            record = self._records[source]
            records.append({
                "identifier": source,
                "step": record[1],
                "fleet_coverage": record[2] / self.COVERAGE_SCALE,
                "complete_sources": record[3],
                "terminal_sources": record[4],
                "source_tiles": record[5],
                "pending_tiles": record[6],
                "local_coverage": record[7] / self.COVERAGE_SCALE,
                "finish_circle": bool(record[8]),
            })
        return {"winner": winner, "known": len(records), "candidates": tuple(records)}
