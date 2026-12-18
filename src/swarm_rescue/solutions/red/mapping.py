# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Incremental scan evidence; navigation cells and submitted pixels stay distinct."""

from collections import deque
import hashlib
import math

import cv2
import numpy as np

from .settings import MappingSettings


class OccupancyMapper:
    def __init__(self, size, settings=None, update_phase=0):
        self.size = tuple(int(v) for v in size)
        self.settings = settings or MappingSettings()
        w, h = self.size
        if w <= 0 or h <= 0:
            raise ValueError("Map dimensions must be positive")
        r = self.settings.resolution
        self.log_odds = np.zeros((math.ceil(h / r), math.ceil(w / r)), np.float32)
        self.observed = np.zeros_like(self.log_odds, dtype=bool)
        self.wall_support = np.zeros((h, w), np.float32)
        self.non_wall_support = np.zeros((h, w), np.float32)
        self.update_phase = int(update_phase) % self.settings.update_interval
        self.last_step = -self.settings.update_interval
        self.scans_used = 0
        self.tile_size = 64
        self._dirty_tiles = deque()
        self._queued_tiles = set()
        self._tile_versions = {}
        self._tile_hashes = {}
        # Diagnostics/state for public semantic-sensor negative evidence.
        self.direct_disposal_negative_updates = 0
        self.direct_disposal_cleared_pixels = 0
        self.disposal_fused_cleared_pixels = 0
        # DISPOSAL_CENTER is a static, explicitly non-wall semantic entity.
        # Keep its exclusion mask separate from dynamic semantic negatives so it
        # can be exchanged between drones and applied after map fusion.
        self.disposal_negative_mask = np.zeros((h, w), dtype=bool)
        self._disposal_points = deque(maxlen=2048)

    def _mark_tiles(self, left, top, right, bottom):
        if right <= left or bottom <= top:
            return
        for row in range(int(top) // self.tile_size, (int(bottom) - 1) // self.tile_size + 1):
            for col in range(int(left) // self.tile_size, (int(right) - 1) // self.tile_size + 1):
                tile = (row, col)
                if tile not in self._queued_tiles:
                    self._queued_tiles.add(tile)
                    self._dirty_tiles.append(tile)

    @property
    def pending_tiles(self):
        return len(self._dirty_tiles)

    def drain_tile_snapshots(self, limit=8):
        """Copy bounded local blocks; unchanged quantized evidence has no new version."""
        result = []
        r = self.settings.resolution
        w, h = self.size
        for _ in range(min(max(0, int(limit)), len(self._dirty_tiles))):
            tile = self._dirty_tiles.popleft()
            self._queued_tiles.remove(tile)
            top, left = tile[0] * self.tile_size, tile[1] * self.tile_size
            bottom, right = min(top + self.tile_size, h), min(left + self.tile_size, w)
            wall = self.wall_support[top:bottom, left:right]
            nav = self.log_odds[top // r:math.ceil(bottom / r), left // r:math.ceil(right / r)]
            observed = self.observed[top // r:math.ceil(bottom / r), left // r:math.ceil(right / r)]
            evidence = (np.rint(np.clip(wall, 0, 30) * 4).astype(np.uint8).tobytes()
                        + np.rint(nav).astype(np.int8).tobytes() + observed.tobytes())
            fingerprint = hashlib.blake2b(evidence, digest_size=16).digest()
            if self._tile_hashes.get(tile) == fingerprint:
                continue
            # Unchanged quantized blocks need no detached copies. Changed
            # snapshots still own all array storage before becoming read-only.
            wall, nav, observed = wall.copy(), nav.copy(), observed.copy()
            self._tile_hashes[tile] = fingerprint
            version = self._tile_versions.get(tile, 0) + 1
            self._tile_versions[tile] = version
            for array in (wall, nav, observed):
                array.setflags(write=False)
            result.append((tile, version, wall, nav, observed))
        return tuple(result)

    @staticmethod
    def _semantic_ray_evidence(distances, angles, semantic):
        """Return current foreground mask plus tighter persistent non-wall evidence.

        The broad mask preserves the original behavior: a semantic foreground
        return is not written as a wall on this scan.  Persistent evidence uses
        a tighter angle/range gate and type-dependent weight, so only Lidar
        surfaces corroborated by the semantic sensor can retire old wall support.
        It never clears the ray *behind* an occluder.
        """
        masked = np.zeros(len(distances), bool)
        persistent = np.zeros(len(distances), np.float32)
        weights = {"DISPOSAL_CENTER": 3.0, "BOMB": 1.5,
                   "DRONE": 0.75, "OTHER": 1.0}
        for obj in semantic:
            weight = weights.get(getattr(obj, "entity_type", None))
            if weight is None:
                continue
            angular_difference = np.abs((angles - obj.angle + np.pi) % (2 * np.pi) - np.pi)
            range_difference = np.abs(distances - obj.distance)
            masked |= ((angular_difference <= math.radians(11))
                       & (range_difference <= 18))
            # A grasped bomb moves with a drone. Keep it out of the current wall
            # scan, but do not leave permanent world-space negative evidence.
            if obj.entity_type == "BOMB" and getattr(obj, "grasped", False):
                continue
            tight = ((angular_difference <= math.radians(6))
                     & (range_difference <= 12))
            persistent[tight] = np.maximum(persistent[tight], weight)
        return masked, persistent

    @staticmethod
    def _non_wall_rays(distances, angles, semantic):
        """Compatibility helper used by tests/diagnostics."""
        return OccupancyMapper._semantic_ray_evidence(distances, angles, semantic)[0]

    def _local_disposal_bbox(self):
        """Robust pixel bbox from accumulated public semantic hit points.

        The semantic sensor reports the visible surface point of a disposal
        center.  Accumulating those points from changing viewpoints gives the
        visible extents of the static rectangular region.  Percentiles prevent
        a single noisy GPS/range sample from permanently expanding the box.
        Coordinates are half-open: (left, top, right, bottom).
        """
        if not self._disposal_points:
            return None
        points = np.asarray(self._disposal_points, dtype=np.float32)
        if len(points) < 8:
            lo = points.min(axis=0)
            hi = points.max(axis=0)
        else:
            lo = np.percentile(points, 2.0, axis=0)
            hi = np.percentile(points, 98.0, axis=0)
        w, h = self.size
        left = max(0, min(w - 1, int(math.floor(lo[0]))))
        top = max(0, min(h - 1, int(math.floor(lo[1]))))
        right = max(left + 1, min(w, int(math.ceil(hi[0])) + 1))
        bottom = max(top + 1, min(h, int(math.ceil(hi[1])) + 1))
        return (left, top, right, bottom)

    @property
    def disposal_bbox(self):
        """Local disposal extent inferred only from public semantics."""
        return self._local_disposal_bbox()

    def _apply_disposal_bbox(self, bbox):
        """Aggressively retire all wall evidence inside a known disposal box."""
        if bbox is None:
            return 0
        left, top, right, bottom = bbox
        if right <= left or bottom <= top:
            return 0
        mask = self.disposal_negative_mask[top:bottom, left:right]
        newly = ~mask
        mask[:] = True
        negative = self.non_wall_support[top:bottom, left:right]
        negative[:] = np.maximum(negative, self.settings.semantic_negative_threshold + 1.0)
        support = self.wall_support[top:bottom, left:right]
        to_clear = support > 0
        cleared = int(np.count_nonzero(to_clear))
        support[to_clear] = 0
        if cleared or np.any(newly):
            self._mark_tiles(left, top, right, bottom)
        self.direct_disposal_cleared_pixels += cleared
        return cleared

    def suppress_disposal_support(self, support):
        """Remove local disposal evidence from a fused support map."""
        arr = np.asarray(support, dtype=np.float32).copy()
        if arr.shape != self.disposal_negative_mask.shape:
            raise ValueError("support shape disagrees with disposal mask")
        mask = self.disposal_negative_mask.copy()
        bbox = self.disposal_bbox
        if bbox is not None:
            left, top, right, bottom = bbox
            mask[top:bottom, left:right] = True
        cleared = int(np.count_nonzero(mask & (arr > 0)))
        arr[mask] = 0
        self.disposal_fused_cleared_pixels += cleared
        return arr, mask, cleared

    def _record_direct_disposal_negative(self, semantic, pose):
        """Aggressively persist DISPOSAL_CENTER as a fleet-shareable non-wall.

        Direct semantic surface hits are immediately cleared with a wide local
        stroke.  Their accumulated extents are then filled as a rectangle, so
        stale Lidar walls in the *interior* disappear in one pass instead of
        waiting for every pixel to receive a matching semantic ray.  Dynamic
        BOMB/DRONE/OTHER detections keep the conservative corroboration path.
        """
        cfg = self.settings
        observations = [obj for obj in semantic
                        if getattr(obj, "entity_type", None) == "DISPOSAL_CENTER"
                        and np.isfinite(getattr(obj, "distance", np.nan))
                        and np.isfinite(getattr(obj, "angle", np.nan))
                        and 0 <= float(obj.distance) <= 205]
        if not observations:
            return 0

        x, y = pose.position
        w, h = self.size
        observations.sort(key=lambda obj: float(obj.angle))
        absolute = np.asarray([float(obj.angle) + pose.heading for obj in observations])
        distances = np.asarray([float(obj.distance) for obj in observations])
        cols = np.rint(x + distances * np.cos(absolute) + w / 2)
        rows = np.rint(-y - distances * np.sin(absolute) + h / 2)
        valid = (np.isfinite(cols) & np.isfinite(rows)
                 & (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h))
        points = np.column_stack((cols[valid], rows[valid])).astype(np.int32)
        if not len(points):
            return 0
        self._disposal_points.extend((int(px), int(py)) for px, py in points)

        # Clear a deliberately wider band around the directly observed static
        # surface.  The full inferred rectangle below handles its interior.
        surface_width = max(11, cfg.stroke_width + 2)
        padding = surface_width + 2
        left, top = np.maximum(points.min(axis=0) - padding, 0)
        right, bottom = np.minimum(points.max(axis=0) + padding + 1, (w, h))
        patch = np.zeros((bottom - top, right - left), np.uint8)
        local = points - np.array([left, top])
        if len(local) > 1:
            differences = np.diff(points, axis=0)
            joined = np.sum(differences ** 2, axis=1) <= 48 ** 2
            if joined.any():
                edges = np.stack((local[:-1][joined], local[1:][joined]), axis=1)
                cv2.polylines(patch, edges, False, 1, surface_width)
        else:
            joined = np.empty(0, dtype=bool)
        isolated = np.ones(len(local), bool)
        if len(local) > 1:
            isolated[:-1] &= ~joined
            isolated[1:] &= ~joined
        for point in local[isolated]:
            cv2.circle(patch, tuple(point), surface_width // 2, 1, -1)

        pixels = patch.astype(bool)
        negative = self.non_wall_support[top:bottom, left:right]
        negative[pixels] = np.maximum(negative[pixels],
                                      cfg.semantic_negative_threshold + 1.0)
        support = self.wall_support[top:bottom, left:right]
        to_clear = pixels & (support > 0)
        cleared = int(np.count_nonzero(to_clear))
        support[to_clear] = 0
        self._mark_tiles(left, top, right, bottom)
        self.direct_disposal_negative_updates += int(np.count_nonzero(pixels))
        self.direct_disposal_cleared_pixels += cleared

        # The aggressive step: once semantic hits reveal non-zero extents in
        # both axes, clear the entire inferred rectangle. As more viewpoints or
        # teammates extend the bbox, the newly revealed interior is retired too.
        bbox = self.disposal_bbox
        if bbox is not None:
            cleared += self._apply_disposal_bbox(bbox)
        return cleared

    def _record_semantic_negative(self, ray_weights, hit_cols, hit_rows, valid):
        """Persist corroborated semantic foreground surfaces and retire stale walls."""
        cfg = self.settings
        w, h = self.size
        eligible = ((ray_weights > 0) & valid
                    & np.isfinite(hit_cols) & np.isfinite(hit_rows)
                    & (hit_cols >= 0) & (hit_cols < w)
                    & (hit_rows >= 0) & (hit_rows < h))
        all_indices = np.flatnonzero(eligible)
        if not len(all_indices):
            return 0

        changed_pixels = 0
        for evidence_weight in np.unique(ray_weights[all_indices]):
            indices = all_indices[ray_weights[all_indices] == evidence_weight]
            pixel_points = np.column_stack((hit_cols[indices], hit_rows[indices])).astype(np.int32)
            padding = cfg.stroke_width
            left, top = np.maximum(pixel_points.min(axis=0) - padding, 0)
            right, bottom = np.minimum(pixel_points.max(axis=0) + padding + 1, (w, h))
            patch = np.zeros((bottom - top, right - left), np.uint8)
            local = pixel_points - np.array([left, top])
            differences = np.diff(pixel_points, axis=0)
            joined = ((np.diff(indices) == 1)
                      & (np.sum(differences ** 2, axis=1) <= cfg.segment_gap ** 2))
            if joined.any():
                edges = np.stack((local[:-1][joined], local[1:][joined]), axis=1)
                cv2.polylines(patch, edges, False, 1, cfg.stroke_width)
            isolated = np.ones(len(local), bool)
            isolated[:-1] &= ~joined
            isolated[1:] &= ~joined
            for point in local[isolated]:
                cv2.circle(patch, tuple(point), cfg.stroke_width // 2, 1, -1)

            pixels = patch.astype(bool)
            negative = self.non_wall_support[top:bottom, left:right]
            negative[pixels] = np.minimum(negative[pixels] + float(evidence_weight), 30)
            confirmed = negative >= cfg.semantic_negative_threshold
            support = self.wall_support[top:bottom, left:right]
            to_clear = pixels & confirmed & (support > 0)
            changed_pixels += int(np.count_nonzero(to_clear))
            support[to_clear] = 0
            self._mark_tiles(left, top, right, bottom)
        return changed_pixels

    def update(self, frame, pose):
        cfg = self.settings
        if (frame.step % cfg.update_interval != self.update_phase
                or frame.step - self.last_step < cfg.update_interval or not pose.valid):
            return False
        if (pose.position_std > cfg.max_position_std
                or pose.heading_std > cfg.max_heading_std or frame.lidar is None):
            return False
        distances = np.asarray(frame.lidar)
        angles = np.asarray(frame.ray_angles)
        if distances.ndim != 1 or angles.shape != distances.shape:
            return False
        valid = np.isfinite(distances) & np.isfinite(angles) & (distances > 0)
        if not valid.any():
            return False
        self.last_step = frame.step
        non_wall, semantic_negative = self._semantic_ray_evidence(
            distances, angles, frame.semantic)
        absolute = angles + pose.heading
        cosines, sines = np.cos(absolute), np.sin(absolute)
        x, y = pose.position
        w, h = self.size
        free_lengths = np.minimum(np.maximum(distances - cfg.free_margin, 0), cfg.hit_range)
        # Sample free rays at half-cell spacing; unique cells get one update/scan.
        samples = np.arange(0, cfg.hit_range, cfg.resolution / 2)
        sample_mask = valid[:, None] & (samples[None, :] <= free_lengths[:, None])
        cols = np.floor((x + cosines[:, None] * samples + w / 2) / cfg.resolution)
        rows = np.floor((-y - sines[:, None] * samples + h / 2) / cfg.resolution)
        inside = (sample_mask & np.isfinite(cols) & np.isfinite(rows)
                  & (cols >= 0) & (cols < self.log_odds.shape[1])
                  & (rows >= 0) & (rows < self.log_odds.shape[0]))
        # A cell-sized marker avoids sorting thousands of repeated ray samples.
        # flatnonzero preserves the previous sorted, unique update order.
        touched = np.zeros(self.log_odds.size, dtype=bool)
        touched[rows[inside].astype(int) * self.log_odds.shape[1]
                + cols[inside].astype(int)] = True
        ids = np.flatnonzero(touched)
        flat = self.log_odds.ravel()
        flat[ids] = np.maximum(flat[ids] - 0.35, -8)
        self.observed.ravel()[ids] = True
        if len(ids):
            coarse_rows, coarse_cols = np.divmod(ids, self.log_odds.shape[1])
            self._mark_tiles(int(coarse_cols.min()) * cfg.resolution,
                             int(coarse_rows.min()) * cfg.resolution,
                             min((int(coarse_cols.max()) + 1) * cfg.resolution, w),
                             min((int(coarse_rows.max()) + 1) * cfg.resolution, h))
        # Rasterize complete rays in a bounded patch. Use the same uncertainty
        # footprint as hits, stopping before the occluder by free_margin.
        ends = np.column_stack((x + cosines[valid] * free_lengths[valid] + w / 2,
                                -y - sines[valid] * free_lengths[valid] + h / 2))
        origin = np.array((x + w / 2, -y + h / 2))
        points = np.rint(np.vstack((origin, ends))).astype(np.int32)
        padding = cfg.stroke_width
        left, top = np.maximum(points.min(axis=0) - padding, 0)
        right, bottom = np.minimum(points.max(axis=0) + padding + 1, (w, h))
        if right > left and bottom > top:
            clear_patch = np.zeros((bottom - top, right - left), np.uint8)
            local = points - np.array((left, top))
            rays = np.stack((np.broadcast_to(local[0], local[1:].shape), local[1:]), axis=1)
            cv2.polylines(clear_patch, rays, False, 1, cfg.stroke_width)
            support = self.wall_support[top:bottom, left:right]
            # The .5 decrement is exactly representable at the bounded support
            # range; in-place masked subtraction avoids a full float64 patch.
            np.subtract(support, .5, out=support, where=clear_patch.astype(bool))
            np.maximum(support, 0, out=support)
            self._mark_tiles(left, top, right, bottom)

        hit_x = x + distances * cosines
        hit_y = y + distances * sines
        hit_cols = np.rint(hit_x + w / 2)
        hit_rows = np.rint(-hit_y + h / 2)
        # Static disposal centers can be projected directly from the public
        # semantic sensor. Do this before Lidar wall insertion so the same frame
        # cannot immediately resurrect that foreground as a wall.
        self._record_direct_disposal_negative(frame.semantic, pose)
        # Dynamic/other semantic evidence remains on the conservative path and
        # is projected through corroborating Lidar endpoints.
        self._record_semantic_negative(semantic_negative, hit_cols, hit_rows, valid)

        hit = valid & ~non_wall & (distances < cfg.hit_range)
        hit &= (hit_cols >= 0) & (hit_cols < w) & (hit_rows >= 0) & (hit_rows < h)
        indices = np.flatnonzero(hit)
        if len(indices):
            pixel_points = np.column_stack((hit_cols[indices], hit_rows[indices])).astype(np.int32)
            coarse_cols = pixel_points[:, 0] // cfg.resolution
            coarse_rows = pixel_points[:, 1] // cfg.resolution
            ids = np.unique(coarse_rows * self.log_odds.shape[1] + coarse_cols)
            flat[ids] = np.minimum(flat[ids] + 1.0, 8)
            self.observed.ravel()[ids] = True
            # Bounding-box patches avoid scanning a whole megapixel map per control step.
            padding = cfg.stroke_width
            left, top = np.maximum(pixel_points.min(axis=0) - padding, 0)
            right, bottom = np.minimum(pixel_points.max(axis=0) + padding + 1, (w, h))
            patch = np.zeros((bottom - top, right - left), np.uint8)
            local = pixel_points - np.array([left, top])
            differences = np.diff(pixel_points, axis=0)
            joined = ((np.diff(indices) == 1) &
                      (np.sum(differences ** 2, axis=1) <= cfg.segment_gap ** 2))
            # Draw connected edges in one OpenCV call. Their round line caps
            # already contain the endpoint disks, so only isolated returns
            # need separate circles. Rasterization remains pixel-identical.
            if joined.any():
                edges = np.stack((local[:-1][joined], local[1:][joined]), axis=1)
                cv2.polylines(patch, edges, False, 1, cfg.stroke_width)
            isolated = np.ones(len(local), bool)
            isolated[:-1] &= ~joined
            isolated[1:] &= ~joined
            for point in local[isolated]:
                cv2.circle(patch, tuple(point), cfg.stroke_width // 2, 1, -1)
            uncertainty = max(pose.position_std, 1) + 100 * pose.heading_std
            weight = min(1.0, 10 / uncertainty)
            support = self.wall_support[top:bottom, left:right]
            # Preserve the old float64 addition/float32 assignment precisely,
            # while evaluating only the sparse pixels carrying hit evidence.
            hit_pixels = patch.astype(bool)
            negative = self.non_wall_support[top:bottom, left:right]
            accepted = hit_pixels & (negative < cfg.semantic_negative_threshold)
            support[accepted] = np.minimum(support[accepted].astype(np.float64) + weight, 30)
            # Persistent semantic confirmation wins over later ambiguous Lidar
            # hits at the same foreground surface.
            support[hit_pixels & ~accepted] = 0
            self._mark_tiles(left, top, right, bottom)
        self.scans_used += 1
        return True

    def exploration_grid(self):
        result = np.full(self.log_odds.shape, -1, np.int8)
        result[self.observed & (self.log_odds < 0)] = 0
        result[self.observed & (self.log_odds >= 0)] = 1
        return result

    def submission_grid(self):
        # There is no navigation inflation or coarse-grid upsampling here.
        return (self.wall_support >= self.settings.support_threshold).astype(np.uint8)

    def coverage(self):
        return float(self.observed.mean())
