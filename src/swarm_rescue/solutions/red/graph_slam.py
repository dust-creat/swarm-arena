# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Sensor-only 2-D graph SLAM, isolated odometry and atomic map revisions.

The EKF is a frontend/initial-guess provider, never a second graph observation.
Graph corrections change map<-odometry, not the EKF posterior or sensor biases.
"""
from dataclasses import dataclass
import json
import math
import time
import zlib

import numpy as np

from .pose_graph import PoseGraph, between, compose, inverse, wrap
from .graph_scan_matcher import GraphScanMatcher
from .lidar_localization import LidarOdometryLocalizer
from .slam_mapping import ScanArchive, BuildJob, commit_maps
from .slam_history_gate import validate_history
from .slam_validation import validate_scans, ValidationSettings


class MapPoseFilter:
    """Expose the committed map frame without resetting the joint AR EKF."""
    def __init__(self, frontend):
        self.frontend = frontend
        self.map_from_odom = np.zeros(3)

    def __getattr__(self, name):
        return getattr(self.frontend, name)

    @property
    def x(self):
        return compose(self.map_from_odom, self.frontend.x)

    @property
    def P(self):
        c, s = np.cos(self.map_from_odom[2]), np.sin(self.map_from_odom[2])
        J = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        # No claim of independent graph marginals; retain frontend uncertainty
        # with a conservative map-frame floor instead of feeding it back twice.
        return J@self.frontend.P@J.T + np.diag([4., 4., math.radians(1.)**2])

    @property
    def velocity(self):
        c, s = np.cos(self.map_from_odom[2]), np.sin(self.map_from_odom[2])
        return np.array([[c, -s], [s, c]]) @ self.frontend.velocity

    @property
    def pose_bias_cov(self):
        c, s = np.cos(self.map_from_odom[2]), np.sin(self.map_from_odom[2])
        return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]]) @ self.frontend.pose_bias_cov

    def update(self, observation):
        self.frontend.update(observation)


@dataclass
class Keyframe:
    node: int
    step: int
    raw_pose: np.ndarray
    odom_pose: np.ndarray
    cloud: np.ndarray


class GraphSLAM:
    MAX_LOCAL_NODES = 160
    MAX_REMOTE_NODES = 40

    def __init__(self, controller):
        self.controller = controller
        self.graph = PoseGraph(self.MAX_LOCAL_NODES+self.MAX_REMOTE_NODES)
        self.archive = ScanArchive(controller.grid.size, controller.id)
        self.matcher = GraphScanMatcher(max_iterations=6)
        self.frontend_localizer = LidarOdometryLocalizer()
        self.keyframes = []
        self.committed_poses = {}
        self.odom = None
        self.odometry_complete = True
        self.last_step = -1
        self.last_optimize = -1000
        self.last_prior = -1000
        self.revision = 0
        self.job = None
        self._optimization_backup = None
        self.last_validation = {}
        self.pending_loop = None
        self.remote = {}
        self.remote_checks = {}
        self.pending_remote = {}
        self.stats = dict(keyframes=0, scan_edges=0, odometry_edges=0,
                          loops=0, cross_robot_loops=0, rebuilds=0,
                          rejected_loops=0, capacity_reached=0,
                          odometry_gaps=0,
                          rejected_optimizations=0,
                          unarchived_scans=0, rejected_history=0, rejected_validation=0,
                          rejected_evidence=0,
                          frontend_seconds=0., backend_seconds=0., rebuild_seconds=0.)

    def update(self, o, ekf):
        if o.t == self.last_step:
            return
        started = time.perf_counter()
        previous_step, self.last_step = self.last_step, o.t
        o._slam_map_due = o.t % 3 == self.controller.id % 3
        raw_filter = ekf.frontend
        self.frontend_localizer.update(o, raw_filter)
        if not raw_filter.initialized:
            return
        raw = raw_filter.x.copy()
        if self.odom is None:
            self.odom = raw.copy()
        elif o.odom is not None:
            odom = np.asarray(o.odom, float)
            if (o.t == previous_step+1 and odom.shape == (3,) and np.isfinite(odom).all()
                    and abs(odom[0]) < 60 and abs(odom[2]) < 1):
                self.odom = compose(self.odom, [odom[0]*math.cos(odom[1]),
                                               odom[0]*math.sin(odom[1]), odom[2]])
            else:
                self.odometry_complete = False
        else:
            self.odometry_complete = False
        points, valid = ((None,None) if o.lidar is None or o.angles is None else
                         LidarOdometryLocalizer._wall_scan(o))
        cloud = (np.asarray(points[valid][::2], dtype=np.float32)
                 if points is not None else np.empty((0, 2), np.float32))
        if len(cloud) >= 30 and self._keyframe_due(o.t, raw):
            self._add_keyframe(o, raw, cloud)
        self.stats['frontend_seconds'] += time.perf_counter()-started

    def after_mapping(self, o, ekf, map_updated):
        """Archive exactly the pose/covariance used by the live wall mapper.

        This runs before semantic beam rewriting and after the actual update.
        Commit only after the replay includes this observation, so generations
        contain identical scans. Keyframe-local coordinates survive map shifts.
        """
        if map_updated and not self.keyframes:
            # A sparse scan can map walls before it can support registration.
            # Give it a gauge anchor so early evidence is never lost on replay.
            points, valid = LidarOdometryLocalizer._wall_scan(o)
            cloud = points[valid][::2] if points is not None else np.empty((0, 2))
            self._add_keyframe(o, ekf.frontend.x.copy(), np.asarray(cloud, np.float32))
        if self.keyframes:
            anchor = self.keyframes[-1]
            relative = between(self.committed_poses[anchor.node], ekf.x)
            captured = self.archive.capture(o, anchor.node, relative, ekf.P)
            if captured and self.job is not None:
                self.job.poses.extend(p.copy() for p in self.graph.poses[len(self.job.poses):])
                self.job.append(self.archive.records[-1], pose=self.graph.poses[anchor.node])
            if map_updated and not captured:
                self.stats['unarchived_scans'] += 1
        elif map_updated:
            self.stats['unarchived_scans'] += 1
        if self.job is not None:
            begin = time.perf_counter()
            if self.job.advance(max_records=4):
                self._commit(ekf)
            self.stats['rebuild_seconds'] += time.perf_counter()-begin

    def _keyframe_due(self, step, pose):
        if not self.keyframes:
            return True
        last = self.keyframes[-1]
        delta = between(last.raw_pose, pose)
        return step-last.step >= 24 and (np.linalg.norm(delta[:2]) >= 65. or
               abs(delta[2]) >= .2 or step-last.step >= 120)

    def _add_keyframe(self, o, raw, cloud):
        if len(self.keyframes) >= self.MAX_LOCAL_NODES or len(self.graph.poses) >= self.graph.max_nodes:
            self.stats['capacity_reached'] += 1
            return
        result = None
        gps = None if o.gps is None else np.asarray(o.gps, float)
        gps_ok = gps is not None and gps.shape == (2,) and np.isfinite(gps).all()
        needs_anchor = False
        if self.keyframes:
            last = self.keyframes[-1]
            result = self.matcher.match(last.cloud, cloud, between(last.raw_pose, raw))
            needs_anchor = not self.odometry_complete and result is None
            if needs_anchor and not gps_ok:
                return  # Do not create a disconnected, fake zero-motion node.
        pose = compose(self.controller.ekf.map_from_odom, raw)
        committed_pose = pose.copy()
        if self.job is not None and self.keyframes:
            last = self.keyframes[-1]
            pose = compose(self.graph.poses[last.node], between(last.raw_pose, raw))
        node = self.graph.add_node(pose)
        self.committed_poses[node] = committed_pose
        if self.keyframes:
            last = self.keyframes[-1]
            delta = between(last.odom_pose, self.odom)
            n = max(1, o.t-last.step)
            sigma = max(3., .04*np.linalg.norm(delta[:2])+.25*math.sqrt(n))
            covariance = np.diag([sigma**2, sigma**2, math.radians(math.sqrt(n))**2])
            if self.odometry_complete:
                self.graph.add_edge(last.node, node, delta, np.linalg.inv(covariance), 'odometry')
                self.stats['odometry_edges'] += 1
            else:
                self.stats['odometry_gaps'] += 1
            if result is not None:
                cov = result.covariance+np.diag([16., 16., math.radians(2.)**2])
                self.graph.add_edge(last.node, node, result.transform, np.linalg.inv(cov), 'scan')
                self.stats['scan_edges'] += 1
        self.odom = raw.copy()
        self.odometry_complete = True
        frame = Keyframe(node, int(o.t), raw.copy(), self.odom.copy(), cloud.copy())
        self.keyframes.append(frame)
        self.stats['keyframes'] = len(self.keyframes)
        # AR GPS/compass readings are not independent at frame cadence. Use
        # sparse raw sensor priors with inflated noise, never EKF means as priors.
        if gps_ok and (needs_anchor or o.t-self.last_prior >= 120):
            compass_ok = o.compass is not None and np.isfinite(float(o.compass))
            heading = float(o.compass) if compass_ok else pose[2]
            std_yaw = math.radians(6.) if compass_ok else 1.e4
            self.graph.add_prior(node, np.r_[gps, heading],
                                 np.diag([1/49., 1/49., 1/std_yaw**2]))
            self.last_prior = o.t
        loop = self._loop_candidate(frame)
        remote_before = self.stats['cross_robot_loops']
        if self.job is None:
            self._receive_peer_constraints(o, frame)
        if self.job is None and o.t-self.last_optimize >= 360 and (
                loop or self.stats['cross_robot_loops'] > remote_before or
                (len(self.keyframes) >= 12 and len(self.keyframes) % 12 == 0)):
            self.optimize(o.t)

    def _loop_candidate(self, current):
        if len(self.keyframes) < 10:
            return False
        pose = self.graph.poses[current.node]
        candidates = [k for k in self.keyframes[:-8] if current.step-k.step >= 180
                      and np.linalg.norm(self.graph.poses[k.node][:2]-pose[:2]) < 110.]
        candidates.sort(key=lambda k: np.linalg.norm(self.graph.poses[k.node][:2]-pose[:2]))
        for previous in candidates[:2]:
            initial = between(self.graph.poses[previous.node], pose)
            result = self.matcher.match(previous.cloud, current.cloud, initial)
            if result is None or result.rmse > 2.5 or result.overlap < .55:
                continue
            reverse = self.matcher.match(current.cloud, previous.cloud, inverse(result.transform))
            if reverse is None:
                continue
            consistency = compose(result.transform, reverse.transform)
            if np.linalg.norm(consistency[:2]) > 2.5 or abs(consistency[2]) > .025:
                continue
            correction = compose(compose(self.graph.poses[previous.node], result.transform), inverse(pose))
            pending = self.pending_loop
            self.pending_loop = (previous.node, current.node, correction, current.step)
            # Repetitive rooms require corroboration by a later keyframe.
            if (pending is None or abs(pending[0]-previous.node) > 3 or pending[1] == current.node
                    or current.step-pending[3] > 180
                    or np.linalg.norm(between(pending[2], correction)[:2]) > 8.
                    or abs(between(pending[2], correction)[2]) > .04):
                return False
            self.graph.add_edge(previous.node, current.node, result.transform,
                np.linalg.inv(result.covariance+np.diag([25.,25.,math.radians(3.)**2])), 'loop')
            self.stats['loops'] += 1
            self.pending_loop = None
            return True
        self.stats['rejected_loops'] += bool(candidates)
        return False

    def optimize(self, step):
        if self.job is not None or not self.keyframes:
            return False
        begin = time.perf_counter()
        self.last_optimize = step
        backup = [pose.copy() for pose in self.graph.poses]
        result = self.graph.optimize(max_nfev=8)
        self.stats['backend_seconds'] += time.perf_counter()-begin
        if result['accepted']:
            live = self._live_pose_check(self.graph.poses)
            invalid = not live['accepted']
            if invalid:
                self.last_validation = dict(live=live)
                self.graph.poses[:] = backup
                self.graph.edges[:] = [edge for edge in self.graph.edges if
                    edge.kind not in ('loop','cross_robot') or getattr(edge,'committed',False)]
                self.stats['rejected_optimizations'] += 1
                return False
        if result['accepted'] and (result['max_translation'] > .5 or result['max_rotation'] > .003):
            old = self._map_poses()
            history = validate_history(old, self.graph.poses, self.keyframes)
            self.last_validation = dict(history=history)
            if not history['accepted'] or self.stats['unarchived_scans']:
                self.graph.poses[:] = backup
                self._drop_pending_edges()
                self.stats['rejected_optimizations'] += 1
                self.stats['rejected_history' if not history['accepted'] else 'rejected_evidence'] += 1
                print('[red-slam-reject] '+json.dumps(dict(identifier=self.controller.id,
                    step=step, phase='history', validation=self.last_validation)), flush=True)
                return False
            # Validate raw geometry before spending time on full map replay.
            # The same check runs again with the latest scans at actual commit.
            if not self._validate_sensor_evidence(self.graph.poses, history, live):
                self.graph.poses[:] = backup
                self._drop_pending_edges()
                self.stats['rejected_optimizations'] += 1
                print('[red-slam-reject] '+json.dumps(dict(identifier=self.controller.id,
                    step=step, phase='independent_scans', validation=self.last_validation)), flush=True)
                return False
            self.job = BuildJob(self.archive, self.graph.poses,
                                self.controller.grid, self.controller.red_map.mapper)
            self._optimization_backup = backup
            return True
        return False

    def _map_poses(self):
        return [self.committed_poses.get(i, pose).copy()
                for i, pose in enumerate(self.graph.poses)]

    def _live_pose_check(self, poses):
        view = self.controller.ekf
        anchor = self.keyframes[-1]
        transform = compose(poses[anchor.node], inverse(anchor.raw_pose))
        proposed = compose(transform, view.frontend.x)
        delta = between(view.x, proposed)
        cumulative = between(view.frontend.x, proposed)
        o = self.controller.o
        gps = None if o is None else o.gps
        gps_ok = gps is not None and np.asarray(gps).shape == (2,) and np.isfinite(gps).all()
        shift, turn = float(np.linalg.norm(delta[:2])), abs(float(delta[2]))
        accepted = bool(np.isfinite(proposed).all() and shift <= 40. and turn <= .25)
        distance = float(np.linalg.norm(proposed[:2]-gps)) if gps_ok else None
        if gps_ok:
            # A single biased GPS reading should not veto an otherwise supported
            # correction; retain a broad absolute bound and a relative worsening bound.
            baseline = float(np.linalg.norm(view.x[:2]-gps))
            accepted &= distance <= 35. and distance <= max(20., baseline+5.)
        return dict(accepted=bool(accepted), translation=shift, rotation=turn,
                    cumulative_translation=float(np.linalg.norm(cumulative[:2])),
                    cumulative_rotation=abs(float(cumulative[2])),
                    gps_distance=distance,
                    requires_strong_validation=bool(shift > (8. if gps_ok else 12.)
                        or turn > (.02 if gps_ok else .05)))

    def _drop_pending_edges(self):
        self.graph.edges[:] = [edge for edge in self.graph.edges if
            edge.kind not in ('loop', 'cross_robot') or getattr(edge, 'committed', False)]

    def _validate_candidate(self, job):
        old = self._map_poses()
        history = validate_history(old, job.poses, self.keyframes)
        live = self._live_pose_check(job.poses)
        self.last_validation = dict(history=history, live=live)
        if not live['accepted']:
            return False
        if not history['accepted']:
            self.stats['rejected_history'] += 1
            return False
        if self.stats['unarchived_scans'] or job.mapper.scans_used != self.controller.red_map.mapper.scans_used:
            self.last_validation['evidence'] = 'archive/live scan mismatch'
            self.stats['rejected_evidence'] += 1
            return False
        return self._validate_sensor_evidence(job.poses, history, live)

    def _validate_sensor_evidence(self, poses, history, live):
        self.last_validation = dict(history=history, live=live)
        strong = history['requires_strong_validation'] or live['requires_strong_validation']
        settings = ValidationSettings(improvement_px=.4, improvement_fraction=.08) if strong else None
        validation = validate_scans(self.archive.records, self._map_poses(), poses,
                                    {frame.step for frame in self.keyframes}, settings=settings)
        self.last_validation['heldout'] = validation
        if not validation['accepted']:
            self.stats['rejected_validation'] += 1
            return False
        return True

    def _commit(self, ekf):
        controller, job = self.controller, self.job
        # A keyframe can be created on a non-mapping phase on the very frame
        # replay catches up. It has no archived scan yet, but defines live pose.
        job.poses.extend(p.copy() for p in self.graph.poses[len(job.poses):])
        anchor = self.keyframes[-1]
        transform = compose(job.poses[anchor.node], inverse(anchor.raw_pose))
        if not self._validate_candidate(job):
            # Replay can take many frames; validate again at the actual commit,
            # not only at the earlier optimization snapshot.
            if self._optimization_backup is not None:
                backup = self._optimization_backup
                self.graph.poses[:] = [backup[i].copy() if i < len(backup) else
                    self.committed_poses.get(i,p).copy() for i,p in enumerate(self.graph.poses)]
            self.graph.edges[:] = [edge for edge in self.graph.edges if
                edge.kind not in ('loop','cross_robot') or getattr(edge,'committed',False)]
            self.job = None
            self._optimization_backup = None
            self.stats['rejected_optimizations'] += 1
            print('[red-slam-reject] '+json.dumps(dict(identifier=controller.id,
                step=controller.t, validation=self.last_validation)), flush=True)
            return
        commit_maps(controller.grid, controller.red_map.mapper, job)
        controller.grid.transforms.clear()
        controller.grid.replace_local(job.nav)
        controller.red_map.mapper._tile_hashes.clear()
        mapper = controller.red_map.mapper
        r, tile_size = mapper.settings.resolution, mapper.tile_size
        occupied = mapper.observed | (mapper.log_odds != 0)
        tiles = {(int(y)*r//tile_size,int(x)*r//tile_size) for y,x in zip(*np.nonzero(occupied))}
        controller.red_map.fusion.begin_epoch(controller.grid.epoch, tiles=tiles)
        # The map and map<-odometry transform become visible together.
        ekf.map_from_odom = transform
        controller.path = []
        controller.last_plan = -1000
        controller.last_decision = -1000
        controller.grid._execution_avoid = []
        self.revision += 1
        self.stats['rebuilds'] += 1
        self.committed_poses = {k.node: job.poses[k.node].copy() for k in self.keyframes}
        self.job = None
        self._optimization_backup = None
        for edge in self.graph.edges:
            edge.committed = True
        print('[red-slam-commit] ' + json.dumps(dict(identifier=controller.id,
            step=controller.t, **self.diagnostics())), flush=True)

    def diagnostics(self):
        return dict(self.stats, revision=self.revision, nodes=len(self.graph.poses),
                    edges=len(self.graph.edges), scans=len(self.archive.records),
                    backend=getattr(self.graph, 'backend_name', 'scipy-sparse-huber'),
                    backend_stats=dict(self.graph.stats), rebuilding=self.job is not None,
                    last_validation=self.last_validation,
                    backend_optimizations=self.graph.stats['optimizations'])

    def payload(self):
        frames = self.keyframes[-2:]
        return dict(protocol='slam-graph-v1', source=self.controller.id,
                    revision=self.revision, epoch=self.controller.grid.epoch,
                    frames=tuple((k.node, k.step, tuple(map(float, self.committed_poses[k.node])),
                        zlib.compress(k.cloud[:120].astype('<f4').tobytes())) for k in frames))

    def _receive_peer_constraints(self, o, current):
        """Verified cross-robot scans constrain a bounded remote anchor graph."""
        messages = list(o.messages or ())[:8]
        if messages:
            offset = len(self.keyframes) % len(messages)
            messages = messages[offset:]+messages[:offset]
        attempts = 0
        for message in messages:
            payload = message.get('slam_graph') if isinstance(message, dict) else None
            if not isinstance(payload, dict) or payload.get('protocol') != 'slam-graph-v1':
                continue
            source = payload.get('source')
            if (type(source) is not int or source == self.controller.id or
                    not 0 <= source < self.controller.team_size):
                continue
            frames = payload.get('frames')
            epoch = payload.get('epoch')
            if type(epoch) is not int or epoch < 0 or not isinstance(frames, tuple):
                continue
            if epoch != self.controller.grid.snapshot_epochs.get(source):
                continue  # Graph anchor must match the source map generation.
            self.retire_remote_epochs(source, epoch)
            for record in frames[:2]:
                try:
                    node, stamp, pose, blob = record
                    if (type(node) is not int or not 0 <= node < 200 or type(stamp) is not int
                            or not 0 <= stamp <= o.t or type(blob) is not bytes or len(blob) > 2048):
                        continue
                    pose = np.asarray(pose, float)
                    if pose.shape != (3,) or not np.isfinite(pose).all():
                        continue
                    if np.linalg.norm(pose[:2]-self.graph.poses[current.node][:2]) > 100.:
                        continue
                    key = source, node, epoch
                    if key in self.remote or self.remote_checks.get(key) == current.node:
                        continue
                    self.remote_checks[key] = current.node
                    if len(self.remote_checks) > 256:
                        self.remote_checks.pop(next(iter(self.remote_checks)))
                    decoder = zlib.decompressobj()
                    raw = decoder.decompress(blob, 961)
                    if not decoder.eof or decoder.unused_data or len(raw) % 8 or len(raw) > 960:
                        continue
                    cloud = np.frombuffer(raw, dtype='<f4').reshape(-1,2)
                    if attempts >= 2:
                        return  # Global budget per local keyframe, not per peer.
                    attempts += 1
                    result = self.matcher.match(cloud, current.cloud, between(pose, self.graph.poses[current.node]))
                    if result is None or result.rmse > 2.5 or result.overlap < .55:
                        continue
                    # Shared GPS frame is only a search seed. Geometry must
                    # independently explain both scans and pass reverse matching.
                    reverse = self.matcher.match(current.cloud, cloud, inverse(result.transform))
                    check = None if reverse is None else compose(result.transform,reverse.transform)
                    if check is None or np.linalg.norm(check[:2]) > 2.5 or abs(check[2]) > .025:
                        continue
                    local_from_peer = compose(compose(self.graph.poses[current.node], inverse(result.transform)), inverse(pose))
                    prior_check = self.pending_remote.get(source)
                    self.pending_remote[source] = (current.node, local_from_peer, epoch, current.step)
                    if (prior_check is None or prior_check[0] == current.node or prior_check[2] != epoch
                            or current.step-prior_check[3] > 180
                            or np.linalg.norm(between(prior_check[1], local_from_peer)[:2]) > 8.
                            or abs(between(prior_check[1], local_from_peer)[2]) > .04):
                        continue
                    if len(self.remote) >= self.MAX_REMOTE_NODES or len(self.graph.poses) >= self.graph.max_nodes:
                        continue
                    remote = self.graph.add_node(pose)
                    self.graph.add_prior(remote, pose, np.diag([1/225.,1/225.,1/math.radians(12.)**2]))
                    self.graph.add_edge(remote, current.node, result.transform,
                        np.linalg.inv(result.covariance+np.diag([36.,36.,math.radians(4.)**2])), 'cross_robot')
                    self.remote[key] = remote
                    self.stats['cross_robot_loops'] += 1
                    self.controller.grid.set_source_transform(source, local_from_peer, epoch)
                except (ValueError, TypeError, OverflowError, zlib.error):
                    continue

    def retire_remote_epochs(self, source, epoch):
        stale = {node for (s, _, e), node in self.remote.items() if s == source and e != epoch}
        if not stale:
            return
        if self.job is not None and self._optimization_backup is not None:
            backup = self._optimization_backup
            self.graph.poses[:] = [backup[i].copy() if i < len(backup) else
                self.committed_poses.get(i, p).copy() for i, p in enumerate(self.graph.poses)]
            self.job = None
            self._optimization_backup = None
        self.graph.edges[:] = [edge for edge in self.graph.edges if
                               edge.i not in stale and edge.j not in stale]
        # Removed graph indices remain fixed nuisance variables, not constraints
        # on live poses. Preserve a weak self prior to avoid zero Jacobian columns.
        for node in stale:
            self.graph.add_prior(node, self.graph.poses[node], np.eye(3)*1.e-6)
        self.remote = {key: node for key, node in self.remote.items() if node not in stale}
        self.remote_checks = {key: value for key, value in self.remote_checks.items() if key[0] != source}
        self.pending_remote.pop(source, None)
