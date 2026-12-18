# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Source-owned atomic navigation snapshots, retractable after SLAM correction."""
import math
import zlib
import cv2
import numpy as np
from .blue_reference_core import BeliefGrid, finite


def warp_grid(array, pose, size, cell, y_down=False, pixel_centres=True):
    """Warp source-world evidence into receiver-world, preserving raster convention."""
    array = np.asarray(array)
    pose = np.asarray(pose, float)
    if (array.ndim != 2 or pose.shape != (3,) or not np.isfinite(pose).all()
            or not math.isfinite(cell) or cell <= 0):
        raise ValueError('Invalid grid transform')
    offset = .5 if pixel_centres else 0.
    sign = -1. if y_down else 1.
    pixel_world = np.array([[cell, 0., offset*cell-size[0]/2.],
                            [0., sign*cell, sign*(offset*cell-size[1]/2.)],
                            [0., 0., 1.]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    world = np.array([[c, -s, pose[0]], [s, c, pose[1]], [0., 0., 1.]])
    affine = (np.linalg.inv(pixel_world)@world@pixel_world)[:2]
    original = array.dtype
    # The navigation stamps are bounded by the simulation horizon and fit
    # exactly in float32. Use float32 for unsupported inputs and float64: some
    # OpenCV builds reverse the transform for float64 warpAffine inputs.
    supported = array.dtype in (np.uint8, np.int16, np.uint16, np.float32)
    work = array if supported else array.astype(np.float32)
    warped = cv2.warpAffine(work, affine, (array.shape[1], array.shape[0]),
                            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0)
    return warped.astype(original, copy=False)


class SlamNavigationGrid(BeliefGrid):
    MAX_PACKET_BYTES = 64*1024

    def __init__(self, size, cell, identifier, team_size):
        super().__init__(size, cell)
        if not 0 <= identifier < team_size:
            raise ValueError('Invalid navigation source')
        self.identifier, self.team_size = int(identifier), int(team_size)
        self._local_logodds = self.logodds.copy()
        self._local_seen = self.seen.copy()
        self._local_coverage = self.coverage.copy()
        self._sources = {}
        self.transforms = {}
        self.version = self.epoch = 0
        self.rejected = 0
        self._packet_cache = None
        self._last_local_step = -1
        self._warped_sources = {}

    @property
    def snapshot_epochs(self):
        return {self.identifier: self.epoch, **{s: data[1] for s, data in self._sources.items()}}

    @property
    def source_transforms(self):
        return {s: pose.copy() for s, (epoch, pose) in self.transforms.items()
                if s in self._sources and self._sources[s][1] == epoch}

    def update(self, o, pose):
        if not getattr(o, '_slam_map_due', True):
            return
        if int(o.t) <= self._last_local_step:
            return
        if not finite(o.lidar) or not finite(o.angles) or len(o.lidar) != len(o.angles):
            return
        fused = self.logodds, self.seen, self.coverage
        before = tuple(x.copy() for x in (self._local_logodds, self._local_seen, self._local_coverage))
        self.logodds, self.seen, self.coverage = self._local_logodds, self._local_seen, self._local_coverage
        try:
            super().update(o, pose)
        finally:
            self.logodds, self.seen, self.coverage = fused
        self._last_local_step = int(o.t)
        if any(not np.array_equal(a, b) for a, b in zip(before,
               (self._local_logodds, self._local_seen, self._local_coverage))):
            self.version += 1
            self._packet_cache = None
            self._recombine()

    def replace_local(self, nav):
        arrays = tuple(np.asarray(getattr(nav, name)) for name in ('logodds', 'seen', 'coverage'))
        if any(a.shape != self.shape or not np.isfinite(a).all() for a in arrays):
            raise ValueError('Invalid rebuilt navigation grid')
        self._local_logodds = np.clip(arrays[0], -4., 4.).astype(np.float32)
        self._local_seen = np.maximum(0, arrays[1]).astype(np.int32)
        self._local_coverage = np.clip(arrays[2], 0., 1.).astype(np.float32)
        self._last_local_step = int(np.max(self._local_seen))
        self.version += 1
        self.epoch += 1
        self._packet_cache = None
        self._recombine()

    def deltas(self, t, maximum=100):
        if self._packet_cache is None:
            blobs = tuple(zlib.compress(x.tobytes(), 1) for x in (
                np.rint(self._local_logodds*16).astype(np.int8),
                np.clip(self._local_seen, 0, 65535).astype('<u2'),
                np.rint(self._local_coverage*255).astype(np.uint8)))
            if sum(map(len, blobs)) > self.MAX_PACKET_BYTES:
                return {}  # Never send partial evidence under an atomic version.
            self._packet_cache = dict(protocol='slam-nav-v1', source=self.identifier,
                version=self.version, epoch=self.epoch, shape=self.shape,
                geometry=(tuple(map(float, self.size)), float(self.cell)), arrays=blobs)
        return dict(self._packet_cache)

    def _decode(self, blob, dtype):
        if type(blob) is not bytes or len(blob) > self.MAX_PACKET_BYTES:
            raise ValueError('Invalid navigation blob')
        expected = math.prod(self.shape)*np.dtype(dtype).itemsize
        decoder = zlib.decompressobj()
        raw = decoder.decompress(blob, expected+1)
        if len(raw) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('Invalid navigation expansion')
        return np.frombuffer(raw, dtype=dtype).reshape(self.shape)

    def merge(self, payload):
        if not isinstance(payload, dict) or payload.get('protocol') != 'slam-nav-v1':
            return False
        try:
            source, version, epoch = (payload.get(k) for k in ('source', 'version', 'epoch'))
            if (type(source) is not int or not 0 <= source < self.team_size
                    or type(version) is not int or not 0 <= version < 2**63
                    or type(epoch) is not int or not 0 <= epoch < 2**63
                    or payload.get('shape') != self.shape
                    or payload.get('geometry') != (tuple(map(float, self.size)), float(self.cell))):
                raise ValueError('Invalid navigation identity')
            if source == self.identifier:
                return False
            previous = self._sources.get(source)
            if previous is not None and (epoch < previous[1] or version <= previous[0]):
                return False
            blobs = payload.get('arrays')
            if (not isinstance(blobs, tuple) or len(blobs) != 3
                    or any(type(b) is not bytes for b in blobs)
                    or sum(map(len, blobs)) > self.MAX_PACKET_BYTES):
                raise ValueError('Invalid navigation arrays')
            odds, seen, coverage = (self._decode(b, d) for b, d in zip(blobs, (np.int8, '<u2', np.uint8)))
            if np.any(np.abs(odds.astype(np.int16)) > 64):
                raise ValueError('Navigation odds out of bounds')
            if previous is not None and epoch != previous[1]:
                self.transforms.pop(source, None)
            self._sources[source] = (version, epoch, odds.astype(np.float32)/16.,
                                     seen.astype(np.int32), coverage.astype(np.float32)/255.)
            self._warped_sources.pop(source, None)
            self._recombine()
            return True
        except (ValueError, TypeError, zlib.error, OverflowError):
            self.rejected += 1
            return False

    def set_source_transform(self, source, pose, epoch):
        pose = np.asarray(pose, dtype=float)
        if (source not in self._sources or epoch != self._sources[source][1]
                or pose.shape != (3,) or not np.isfinite(pose).all()):
            return False
        self.transforms[source] = (epoch, pose.copy())
        self._warped_sources.pop(source, None)
        self._recombine()
        return True

    def _recombine(self):
        odds = np.where(self._local_seen > 0, self._local_logodds, 0.).copy()
        seen, coverage = self._local_seen.copy(), self._local_coverage.copy()
        for source, (_, epoch, logs, obs, cover) in self._sources.items():
            transform = self.transforms.get(source)
            if transform is not None and transform[0] == epoch:
                if source not in self._warped_sources:
                    self._warped_sources[source] = tuple(warp_grid(a, transform[1], self.size, self.cell)
                                                        for a in (logs, obs, cover))
                logs, obs, cover = self._warped_sources[source]
            odds += np.where(obs > 0, logs, 0.)
            seen = np.maximum(seen, obs)
            coverage = np.maximum(coverage, cover)
        self.logodds[:] = np.clip(odds, -4., 4.)
        self.seen[:] = seen
        self.coverage[:] = coverage
        # BeliefGrid.inflated already keys its cache by the occupied mask.
        # Timestamp-only peer updates must not rebuild identical inflation.
        self.dirty.clear()  # Whole source snapshots supersede legacy dirty deltas.
