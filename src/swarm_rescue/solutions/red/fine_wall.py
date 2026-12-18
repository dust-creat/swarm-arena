# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Submission-only fine wall evidence using the blue PoseEKF pose.

This layer never participates in navigation.  It preserves the old red mapper's
useful property for scoring -- full-resolution connected Lidar wall strokes --
while the blue BeliefGrid remains the sole navigation/map-planning state.
"""
from __future__ import annotations

from .settings import MappingSettings

from collections import deque
import math
import zlib

import cv2
import numpy as np


class FineWallSupport:
    TILE = 64
    SCALE = 4.0
    MAX_SUPPORT = 30.0

    def __init__(self, size, identifier, team_size, update_interval=3,
                 stroke_width=9, hit_range=MappingSettings().hit_range, support_threshold=2.5):
        self.size = tuple(map(int, size))
        self.identifier = int(identifier)
        self.team_size = int(team_size)
        self.update_interval = int(update_interval)
        self.stroke_width = int(stroke_width)
        self.hit_range = float(hit_range)
        self.support_threshold = float(support_threshold)
        w, h = self.size
        self.wall_support = np.zeros((h, w), np.float32)
        self._dirty = deque()
        self._queued = set()
        self._versions = {}
        self._tiles = {}  # (source,row,col) -> (version,h,w,compressed bytes)
        self._relay_cursor = 0
        self.scans_used = 0

    @staticmethod
    def _semantic_non_wall(distances, angles, semantic):
        mask = np.zeros(len(distances), dtype=bool)
        for item in semantic:
            if item.entity_type not in ("BOMB", "DRONE", "DISPOSAL_CENTER", "OTHER"):
                continue
            da = np.abs((angles - float(item.angle) + np.pi) % (2 * np.pi) - np.pi)
            dr = np.abs(distances - float(item.distance))
            mask |= (da <= math.radians(11.0)) & (dr <= 18.0)
        return mask

    def _mark_tiles(self, left, top, right, bottom):
        if right <= left or bottom <= top:
            return
        for row in range(top // self.TILE, (bottom - 1) // self.TILE + 1):
            for col in range(left // self.TILE, (right - 1) // self.TILE + 1):
                key = (row, col)
                if key not in self._queued:
                    self._queued.add(key)
                    self._dirty.append(key)

    def update(self, frame, pose, covariance):
        """Accumulate connected fine-resolution wall hits from one scan."""
        if frame.step % self.update_interval != self.identifier % self.update_interval:
            return False
        if frame.lidar is None or len(frame.lidar) != len(frame.ray_angles):
            return False
        distances = np.asarray(frame.lidar, dtype=float)
        angles = np.asarray(frame.ray_angles, dtype=float)
        valid = np.isfinite(distances) & np.isfinite(angles) & (distances > 0)
        if not np.any(valid):
            return False

        covariance = np.asarray(covariance, dtype=float)
        position_std = math.sqrt(max(0.0, float(max(covariance[0, 0], covariance[1, 1]))))
        heading_std = math.sqrt(max(0.0, float(covariance[2, 2])))
        if position_std > 12.0 or heading_std > 0.13:
            return False

        non_wall = self._semantic_non_wall(distances, angles, frame.semantic)
        hit = valid & ~non_wall & (distances < self.hit_range)
        indices = np.flatnonzero(hit)
        if not len(indices):
            return False

        x, y, heading = float(pose[0]), float(pose[1]), float(pose[2])
        absolute = heading + angles[indices]
        w, h = self.size
        cols = np.rint(x + distances[indices] * np.cos(absolute) + w / 2).astype(int)
        rows = np.rint(-y - distances[indices] * np.sin(absolute) + h / 2).astype(int)
        inside = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
        if not np.any(inside):
            return False
        indices = indices[inside]
        points = np.column_stack((cols[inside], rows[inside])).astype(np.int32)

        padding = self.stroke_width + 1
        left, top = np.maximum(points.min(axis=0) - padding, 0)
        right, bottom = np.minimum(points.max(axis=0) + padding + 1, (w, h))
        patch = np.zeros((bottom - top, right - left), np.uint8)
        local = points - np.array([left, top])

        if len(points) > 1:
            differences = np.diff(points, axis=0)
            joined = ((np.diff(indices) == 1)
                      & (np.sum(differences ** 2, axis=1) <= 22.0 ** 2))
            if np.any(joined):
                edges = np.stack((local[:-1][joined], local[1:][joined]), axis=1)
                cv2.polylines(patch, edges, False, 1, self.stroke_width, cv2.LINE_8)
        else:
            joined = np.empty(0, dtype=bool)

        isolated = np.ones(len(local), dtype=bool)
        if len(local) > 1:
            isolated[:-1] &= ~joined
            isolated[1:] &= ~joined
        for point in local[isolated]:
            cv2.circle(patch, tuple(point), self.stroke_width // 2, 1, -1)

        uncertainty = max(position_std, 1.0) + 100.0 * heading_std
        weight = min(1.0, 10.0 / uncertainty)
        pixels = patch.astype(bool)
        support = self.wall_support[top:bottom, left:right]
        support[pixels] = np.minimum(
            support[pixels].astype(np.float64) + weight, self.MAX_SUPPORT)
        self._mark_tiles(int(left), int(top), int(right), int(bottom))
        self.scans_used += 1
        return True

    def _encode_local(self, tile):
        row, col = tile
        h, w = self.wall_support.shape
        top, left = row * self.TILE, col * self.TILE
        bottom, right = min(top + self.TILE, h), min(left + self.TILE, w)
        quantized = np.rint(np.clip(
            self.wall_support[top:bottom, left:right], 0, self.MAX_SUPPORT
        ) * self.SCALE).astype(np.uint8)
        version = self._versions.get(tile, 0) + 1
        self._versions[tile] = version
        record = (self.identifier, row, col, version,
                  quantized.shape[0], quantized.shape[1],
                  zlib.compress(quantized.tobytes(), 1))
        self._tiles[(self.identifier, row, col)] = record
        return record

    def packet(self, limit=4):
        """Return bounded changed local tiles plus rotating cached relays."""
        selected = []
        while self._dirty and len(selected) < limit:
            tile = self._dirty.popleft()
            self._queued.discard(tile)
            selected.append(self._encode_local(tile))

        if len(selected) < limit and self._tiles:
            keys = sorted(self._tiles)
            start = self._relay_cursor % len(keys)
            for offset in range(len(keys)):
                record = self._tiles[keys[(start + offset) % len(keys)]]
                if record not in selected:
                    selected.append(record)
                    if len(selected) >= limit:
                        break
            self._relay_cursor = (start + max(1, len(selected))) % len(keys)
        return tuple(selected)

    def receive(self, messages):
        h_total, w_total = self.wall_support.shape
        for message in messages:
            if not isinstance(message, dict):
                continue
            for record in message.get("fine_wall_tiles", ())[:8]:
                try:
                    source, row, col, version, h, w, blob = record
                    source, row, col, version, h, w = map(
                        int, (source, row, col, version, h, w))
                except (TypeError, ValueError):
                    continue
                if not (0 <= source < self.team_size) or source == self.identifier:
                    continue
                if row < 0 or col < 0 or version < 1 or not isinstance(blob, bytes):
                    continue
                top, left = row * self.TILE, col * self.TILE
                expected_h = min(self.TILE, h_total - top)
                expected_w = min(self.TILE, w_total - left)
                if h != expected_h or w != expected_w or h <= 0 or w <= 0:
                    continue
                key = (source, row, col)
                previous = self._tiles.get(key)
                if previous is not None and version <= previous[3]:
                    continue
                try:
                    raw = zlib.decompress(blob)
                except zlib.error:
                    continue
                if len(raw) != h * w:
                    continue
                self._tiles[key] = (source, row, col, version, h, w, blob)

    def fused_support(self):
        """Sum source-preserving fine evidence for final submission only."""
        result = self.wall_support.astype(np.float32, copy=True)
        h_total, w_total = result.shape
        for (source, row, col), record in self._tiles.items():
            if source == self.identifier:
                continue
            _, _, _, _, h, w, blob = record
            try:
                tile = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
            except zlib.error:
                continue
            if tile.size != h * w:
                continue
            top, left = row * self.TILE, col * self.TILE
            bottom, right = min(top + h, h_total), min(left + w, w_total)
            result[top:bottom, left:right] += (
                tile.reshape(h, w)[:bottom-top, :right-left].astype(np.float32) / self.SCALE)
        np.clip(result, 0, self.MAX_SUPPORT, out=result)
        return result

    def diagnostics(self):
        sources = sorted({self.identifier} | {key[0] for key in self._tiles})
        return {"scans_used": int(self.scans_used), "sources": sources,
                "cached_tiles": int(len(self._tiles)),
                "pending_local_tiles": int(len(self._dirty))}
