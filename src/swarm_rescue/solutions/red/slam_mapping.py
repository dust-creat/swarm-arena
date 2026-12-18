# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Detached anchor-local scan submaps and transactional dual-map replay."""
from dataclasses import dataclass

import numpy as np

from .blue_reference_core import BeliefGrid
from .mapping import OccupancyMapper
from .pose_graph import compose
from .red_mapping_grid import RedMappingGrid


def _array(value, dtype=float):
    if value is None:
        return None
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Detection:
    kind: str
    distance: float
    angle: float
    grasped: bool


@dataclass(frozen=True)
class ArchivedObservation:
    t: int
    walltime: float
    lidar: np.ndarray
    angles: np.ndarray
    detections: tuple
    red_bomb_beams: np.ndarray | None
    health: float


@dataclass(frozen=True)
class ScanRecord:
    node_id: int
    local_pose: np.ndarray
    observation: ArchivedObservation
    covariance: np.ndarray


class ScanArchive:
    """Finite raw evidence grouped by graph anchor; no silent history eviction."""
    def __init__(self, size, identifier, max_records=2400):
        self.size = tuple(size)
        self.identifier = int(identifier)
        self.max_records = int(max_records)
        if min(self.size) <= 0 or self.max_records <= 0:
            raise ValueError('Expected positive map size and archive capacity')
        self.records = []
        self.last_step = -1
        self.stats = dict(captured=0, full=0, invalid=0)

    def capture(self, o, node_id, local_pose, covariance):
        step = int(o.t)
        if step <= self.last_step or step % 3 != self.identifier % 3:
            return False
        if len(self.records) >= self.max_records:
            self.stats['full'] += 1
            return False
        pose, cov = np.asarray(local_pose, float), np.asarray(covariance, float)
        if (not isinstance(node_id, (int, np.integer)) or node_id < 0 or
                pose.shape != (3,) or cov.shape != (3, 3) or
                not np.isfinite(pose).all() or not np.isfinite(cov).all() or
                o.lidar is None or o.angles is None):
            self.stats['invalid'] += 1
            return False
        lidar, angles = _array(o.lidar), _array(o.angles)
        if lidar.ndim != 1 or lidar.shape != angles.shape:
            self.stats['invalid'] += 1
            return False
        detections = tuple(Detection(str(d.kind), float(d.distance), float(d.angle),
                                     bool(d.grasped)) for d in (o.detections or ()))
        observation = ArchivedObservation(step, float(o.walltime), lidar, angles,
            detections, _array(getattr(o, 'red_bomb_beams', None), bool),
            float(getattr(o, 'health', 100.)))
        self.records.append(ScanRecord(int(node_id), _array(pose), observation, _array(cov)))
        self.last_step = step
        self.stats['captured'] += 1
        return True


class BuildJob:
    """Render into private shadow maps; callers commit only after catch-up."""
    def __init__(self, archive, poses, nav_template, mapper_template):
        self.poses = [_array(p) for p in poses]
        self.records = list(archive.records)
        self.nav = BeliefGrid(archive.size, cell=nav_template.cell)
        self.mapper = OccupancyMapper(archive.size, settings=mapper_template.settings,
                                      update_phase=archive.identifier)
        self.cursor = 0
        self.committed = False
        self._last_step = self.records[-1].observation.t if self.records else -1

    @property
    def done(self):
        return self.cursor == len(self.records)

    def append(self, record, pose=None):
        if self.committed:
            raise ValueError('A committed replay cannot accept new records')
        if record.observation.t <= self._last_step:
            raise ValueError('Replay records must have strictly increasing steps')
        if record.node_id >= len(self.poses):
            if record.node_id != len(self.poses) or pose is None:
                raise ValueError('A new anchor needs its pose in replay coordinates')
            self.poses.append(_array(pose))
        self.records.append(record)
        self._last_step = record.observation.t

    def advance(self, max_records=8):
        if self.committed:
            raise ValueError('A committed replay cannot be advanced')
        count = max(0, int(max_records))
        stop = min(len(self.records), self.cursor+count)
        for record in self.records[self.cursor:stop]:
            if not 0 <= record.node_id < len(self.poses):
                raise ValueError('Scan anchor absent from graph pose snapshot')
            pose = compose(self.poses[record.node_id], record.local_pose)
            o = record.observation
            self.nav.update(o, pose)
            self.mapper.update(RedMappingGrid._frame(o),
                               RedMappingGrid._pose(pose, record.covariance))
            # A static semantic disposal footprint belongs to the same frame.
            bbox = self.mapper.disposal_bbox
            if bbox is not None:
                left, top, right, bottom = bbox
                width, height = self.mapper.size
                self.nav.set_disposal_bbox((left-width/2, height/2-bottom,
                                            right-width/2, height/2-top))
            self.cursor += 1
        return self.done


def commit_maps(live_nav, live_mapper, job):
    """Swap an entire generation, including zero evidence at old wall sites.

    Publication versions/hashes/queues belong to the live source and survive
    replay. Marking all tiles sends newer zero blocks for withdrawn evidence.
    This function must execute in the controller thread between observations.
    """
    if not job.done or job.committed:
        raise ValueError('Cannot commit an unfinished replay')
    if live_nav.shape != job.nav.shape or live_mapper.size != job.mapper.size:
        raise ValueError('Replay geometry differs from live maps')
    for name in ('logodds', 'seen', 'coverage', 'bomb_probability'):
        setattr(live_nav, name, getattr(job.nav, name))
    live_nav.disposal_bbox = job.nav.disposal_bbox
    live_nav._disposal_mask_cache = job.nav._disposal_mask_cache
    live_nav._wall_signature = None
    live_nav._inflation_cache.clear()
    live_nav.dirty.update(np.ndindex(live_nav.shape))
    for name in ('log_odds', 'observed', 'wall_support', 'non_wall_support',
                 'disposal_negative_mask', '_disposal_points', 'last_step', 'scans_used',
                 'direct_disposal_negative_updates', 'direct_disposal_cleared_pixels',
                 'disposal_fused_cleared_pixels'):
        setattr(live_mapper, name, getattr(job.mapper, name))
    width, height = live_mapper.size
    live_mapper._mark_tiles(0, 0, width, height)
    job.committed = True
