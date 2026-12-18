# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Sensor-only Lidar/odometry localization for the red autonomous controller.

The 4-fold wall-orientation observation is established while the compass works;
when the compass disappears it is a genuine observation, not a commanded turn.
Overlapping scans also constrain translation.  No map, simulator or true-pose API
is used.  All coordinates are the public sensor/estimated world frame.
"""
from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np

from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR

from .scan_registration import RelativeScanMatcher


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class LidarOdometryLocalizer:
    """Map-referenced, compass-anchored Manhattan heading and scan translation."""

    def __init__(self):
        self.axis_votes = 0
        self.axis_confirmed = False
        self.clouds = deque(maxlen=12)
        self.last_scan = -100
        self.was_without_gps = False
        self.heading_updates = 0
        self.translation_updates = 0
        self.wall_landmarks = [[], []]  # vertical x / horizontal y
        self.wall_updates = 0
        self.relative_scans = RelativeScanMatcher()
        self.relative_heading_updates = 0
        self.relative_last_scan_step = None

    @staticmethod
    def _wall_scan(observation):
        ranges = np.asarray(observation.lidar, dtype=float)
        angles = np.asarray(observation.angles, dtype=float)
        if ranges.ndim != 1 or len(ranges) != len(angles) or len(ranges) < 25:
            return None, None
        valid = (np.isfinite(ranges) & np.isfinite(angles)
                 & (ranges > 8) & (ranges < MAX_RANGE_LIDAR_SENSOR - 12.0))
        bomb = getattr(observation, "red_bomb_beams", None)
        if bomb is not None and len(bomb) == len(valid):
            valid &= ~np.asarray(bomb, bool)
        for obj in observation.detections or ():
            if obj.kind not in ("BOMB", "DRONE", "DISPOSAL_CENTER", "OTHER"):
                continue
            difference = np.abs((angles - obj.angle + math.pi) % (2 * math.pi) - math.pi)
            valid &= ~((difference < math.radians(11))
                       & (np.abs(ranges - obj.distance) < 20))
        points = np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))
        return points, valid

    @staticmethod
    def wall_heading(points, valid):
        """Wall tangent orientation modulo pi/2, with a segment quality score.

        Use several points *on the same continuous surface*, not single noisy
        ray-to-ray differences. A corner or an occluding object is rejected by
        its cross-track residual and depth discontinuity.
        """
        lag = 8
        if points is None or len(points) < 25:
            return None
        idx = np.arange(0, len(points)-lag, 2)
        keep = valid[idx] & valid[idx+lag] & valid[idx+lag//2]
        displacement = points[idx+lag] - points[idx]
        length = np.linalg.norm(displacement, axis=1)
        middle = points[idx+lag//2] - points[idx]
        deviation = np.abs(displacement[:, 0]*middle[:, 1]
                           - displacement[:, 1]*middle[:, 0]) / np.maximum(length, 1)
        # A depth discontinuity can coincidentally form an apparent straight
        # segment. The quarter points expose those false tangents.
        for offset in (2, 6):
            sample = points[idx+offset]-points[idx]
            residual = np.abs(displacement[:, 0]*sample[:, 1]
                              - displacement[:, 1]*sample[:, 0]) / np.maximum(length, 1)
            keep &= valid[idx+offset] & (residual < 6.)
        keep &= (length > 17) & (length < 105) & (deviation < 6.)
        if np.count_nonzero(keep) < 9:
            return None
        vectors = displacement[keep]
        length = length[keep]
        theta = np.arctan2(vectors[:, 1], vectors[:, 0])
        weights = np.minimum(length, 65.)
        resultant = np.sum(weights * np.exp(4j * theta)) / np.sum(weights)
        concentration = abs(resultant)
        if concentration < .72 or np.sum(weights) < 260:
            return None
        # If world walls are parallel to x/y, their tangent angle is a
        # multiple of pi/2. The measured body bearing gives absolute heading
        # modulo pi/2 (resolved using the continuous odometry prediction).
        heading_modulo = -.25 * float(np.angle(resultant))
        return heading_modulo, concentration, int(np.count_nonzero(keep))

    @staticmethod
    def _axis_walls(points, valid, pose):
        """Observed wall-face coordinates from straight Lidar segments.

        An axis-aligned wall measures exactly one world translation component:
        x for vertical walls, y for horizontal walls. Unlike point-cloud ICP,
        this does not pretend movement *along* a straight wall is observable.
        """
        if points is None:
            return ((), ())
        lag = 8
        idx = np.arange(0, len(points)-lag, 2)
        span = points[idx+lag]-points[idx]
        length = np.linalg.norm(span, axis=1)
        mid = points[idx+lag//2]-points[idx]
        residual = np.abs(span[:, 0]*mid[:, 1]-span[:, 1]*mid[:, 0])/np.maximum(length, 1.)
        supported = (valid[idx] & valid[idx+lag//2] & valid[idx+lag]
                     & (length > 17) & (length < 105) & (residual < 5.))
        for offset in (2,6):
            q = points[idx+offset]-points[idx]
            error = np.abs(span[:, 0]*q[:, 1]-span[:, 1]*q[:, 0])/np.maximum(length, 1.)
            supported &= valid[idx+offset] & (error < 6.)
        if not np.any(supported):
            return ((), ())
        theta = float(pose[2])
        c, s = math.cos(theta), math.sin(theta)
        tangent = np.arctan2(span[:, 1], span[:, 0])+theta
        # A 12 degree angular tolerance rejects most rounded/corner returns.
        axial = np.abs(np.sin(2*tangent)) < math.sin(math.radians(24))
        supported &= axial
        local = points[idx+lag//2]
        world_x = pose[0]+local[:, 0]*c-local[:, 1]*s
        world_y = pose[1]+local[:, 0]*s+local[:, 1]*c
        wall_data = []
        for axis, selection, coordinate in ((0, np.abs(np.sin(tangent)) > np.abs(np.cos(tangent)), world_x),
                                            (1, np.abs(np.sin(tangent)) <= np.abs(np.cos(tangent)), world_y)):
            values = np.sort(coordinate[supported & selection])
            clusters = []
            if len(values):
                start = 0
                for k in range(1,len(values)+1):
                    if k == len(values) or values[k]-values[k-1] > 8.:
                        cluster = values[start:k]
                        if len(cluster) >= 3 and np.std(cluster) <= 4.:
                            clusters.append((float(np.median(cluster)),len(cluster)))
                        start = k
            wall_data.append(tuple(clusters))
        return tuple(wall_data)

    def _correct_with_walls(self, walls, ekf, gps_ok):
        """Fuse repeat observations of each *measured* wall coordinate."""
        for axis, observations in enumerate(walls):
            landmarks = self.wall_landmarks[axis]
            residuals = []
            for measured, samples in observations:
                if landmarks:
                    nearest = min(landmarks,key=lambda line: abs(line[0]-measured))
                    displacement = nearest[0]-measured
                    if abs(displacement) < 18.:
                        if not gps_ok and nearest[1] >= 2:
                            residuals.append((displacement,samples))
                        if gps_ok:
                            nearest[0] = .95*nearest[0]+.05*measured
                        nearest[1] = min(100, nearest[1]+1)
                        continue
                landmarks.append([measured, 1])
            if residuals and not gps_ok:
                corrections = np.asarray([item[0] for item in residuals])
                weights = np.asarray([item[1] for item in residuals])
                delta = float(np.median(np.repeat(corrections,weights)))
                if np.max(np.abs(corrections-delta)) < 7.:
                    H = np.zeros((1,3))
                    H[0,axis] = 1.
                    ekf.correct(H,np.array([delta]),np.array([[6.]]))
                    self.wall_updates += 1

    @staticmethod
    def _match_translation(points, valid, x, clouds):
        """Scan-to-submap truncated-distance search, correcting observable axes.

        Matching is to a rolling collection of *earlier* frames. The current
        scan is inserted only after this correction; this avoids self-matching.
        No unconstrained scan-to-scan rigid rotation can override the Manhattan
        heading measurement.
        """
        if len(clouds) < 2:
            return ()
        previous = np.concatenate(tuple(clouds), axis=0)
        origin = np.asarray(x[:2], float)
        previous = previous[np.all(np.abs(previous - origin) < 245, axis=1)]
        if len(previous) < 35:
            return ()
        half, resolution = 62, 4.0
        canvas = np.full((2*half+1, 2*half+1), 255, dtype=np.uint8)
        indices = np.rint((previous-origin)/resolution).astype(np.int32) + half
        inside = np.all((indices >= 1) & (indices < 2*half), axis=1)
        indices = indices[inside]
        if len(indices) < 35:
            return ()
        canvas[indices[:, 1], indices[:, 0]] = 0
        depth = cv2.distanceTransform(canvas, cv2.DIST_L2, 3) * resolution
        moving = points[valid][::2]
        if len(moving) < 25:
            return ()
        angle = float(x[2])
        c, s = math.cos(angle), math.sin(angle)
        moving_world = np.column_stack((moving[:, 0]*c - moving[:, 1]*s,
                                        moving[:, 0]*s + moving[:, 1]*c))
        moving_cell = moving_world/resolution + half
        offsets = (-8., -4., 0., 4., 8.)
        scores = np.empty((len(offsets), len(offsets)))
        hits = np.empty_like(scores, dtype=int)
        for ix, dx in enumerate(offsets):
            for iy, dy in enumerate(offsets):
                xy = np.rint(moving_cell + np.array((dx, dy))/resolution).astype(int)
                good = np.all((xy >= 0) & (xy < 2*half+1), axis=1)
                distances = np.full(len(xy), 22., dtype=float)
                distances[good] = depth[xy[good, 1], xy[good, 0]]
                hits[ix, iy] = np.count_nonzero(distances < 9.)
                # Newly discovered walls are not necessarily in the submap.
                # Match the best-supported half, not all new endpoints.
                kept = np.partition(distances, len(distances)//2)[:len(distances)//2]
                scores[ix, iy] = np.mean(np.minimum(kept, 20.)**2)
        best_index = np.unravel_index(int(np.argmin(scores)), scores.shape)
        ix, iy = best_index
        if (scores[ix, iy] > 55. or hits[ix, iy] < max(16, int(.27*len(moving)))
                or scores[2, 2] - scores[ix, iy] < 1.5):
            return ()
        corrections = []
        for axis, index in enumerate((ix, iy)):
            if index == 0 or index == 4:
                continue
            if axis == 0:
                curvature = (scores[index-1, iy]+scores[index+1, iy]
                             - 2*scores[index, iy])
            else:
                curvature = (scores[ix, index-1]+scores[ix, index+1]
                             - 2*scores[ix, index])
            if curvature > 3.5:
                corrections.append((axis, offsets[index], max(4., 36./curvature)))
        return tuple(corrections)

    def update(self, observation, ekf):
        if not ekf.initialized or observation.lidar is None or observation.angles is None:
            return
        # The original red occupancy mapper updates once in three steps;
        # scan matching at the same frequency controls CPU and map consistency.
        if observation.t - self.last_scan < 3:
            return
        self.last_scan = observation.t
        points, valid = self._wall_scan(observation)
        if points is None:
            return
        gps_ok = observation.gps is not None and np.all(np.isfinite(observation.gps))
        compass_ok = observation.compass is not None and np.all(np.isfinite(np.asarray(observation.compass)))
        no_absolute = not gps_ok and not compass_ok
        heading = self.wall_heading(points, valid)
        absolute_heading_used = False
        if heading is not None:
            heading_modulo, concentration, segments = heading
            # Equivalent cardinal orientations are resolved by odometry;
            # use a symmetric modulo
            # reduction to avoid a discontinuity at +/-pi/4.
            measured = ekf.x[2] + ((heading_modulo-ekf.x[2]+math.pi/4)
                                   % (math.pi/2) - math.pi/4)
            disagreement = abs(_wrap(measured - ekf.x[2]))
            if compass_ok:
                # A real compass verifies whether this environment *actually*
                # has world-axis-aligned walls (Map05 also has diagonal walls).
                if disagreement < .12 and concentration > .78:
                    self.axis_votes = min(8, self.axis_votes+1)
                else:
                    self.axis_votes = max(0, self.axis_votes-2)
                self.axis_confirmed = self.axis_votes >= 3
            elif no_absolute:
                # Entry can precede the first useful wall view. A cardinal
                # heading is still identifiable near the previous compass
                # anchor once three independent scans agree with odometry.
                if not self.axis_confirmed and disagreement < .12 and concentration > .8:
                    self.axis_votes += 1
                    self.axis_confirmed = self.axis_votes >= 3
                if self.axis_confirmed and disagreement < .35:
                    R = np.array([[max(.00035, .006*(1-concentration)
                                        + .00035*40/max(segments, 10))]])
                    ekf.correct(np.array([[0., 0., 1.]]),
                                np.array([_wrap(measured-ekf.x[2])]), R)
                    ekf.x[2] = _wrap(ekf.x[2])
                    self.heading_updates += 1
                    absolute_heading_used = True
        # Relative scan matching works without a global Manhattan axis. It is
        # specifically needed when all absolute-heading corrections are gated
        # out for a long GPS outage. The matching motion is estimated jointly
        # with translation, but only observable yaw is fused here.
        relative = self.relative_scans.observe(points, valid, ekf.x,
                                               allow_correction=(no_absolute and
                                                                 not absolute_heading_used))
        scan_elapsed = (observation.t - self.relative_last_scan_step
                        if self.relative_last_scan_step is not None else None)
        if self.relative_scans.reference_updated:
            self.relative_last_scan_step = observation.t
        if relative is not None and scan_elapsed is not None:
            _, delta_yaw, yaw_variance = relative
            # A relative scan rotation constrains only motion SINCE the last
            # scan; it is not an independent absolute yaw measurement. Do not
            # use the *whole* EKF P_tt as the innovation prior (that would
            # incorrectly collapse uncertainty accumulated before the scan).
            # Sensor model: odometer theta has sigma 1 degree / simulator step.
            increment_variance = min(scan_elapsed, 12)*math.radians(1.)**2
            gain = increment_variance/(increment_variance+yaw_variance)
            if abs(delta_yaw) < math.radians(8.):
                ekf.x[2] = _wrap(ekf.x[2] + gain*delta_yaw)
                # Deliberately leave the global covariance conservative;
                # relative measurements do not resolve absolute yaw error.
                self.relative_heading_updates += 1
        if gps_ok and self.was_without_gps:
            # Absolute position has already been corrected by PoseEKF. Do not
            # tie new anchored scans to old, potentially drifting point clouds.
            self.clouds.clear()
        self.was_without_gps = not gps_ok
        if self.axis_confirmed:
            wall_faces = self._axis_walls(points, valid, ekf.x)
            self._correct_with_walls(wall_faces, ekf, gps_ok)
        if no_absolute and self.axis_confirmed:
            corrections = self._match_translation(points, valid, ekf.x, self.clouds)
            for axis, displacement, variance in corrections:
                H = np.zeros((1, 3))
                H[0, axis] = 1.
                ekf.correct(H, np.array([displacement]), np.array([[variance]]))
            if corrections:
                self.translation_updates += 1
        if np.count_nonzero(valid) >= 20:
            moving = points[valid][::2]
            c, s = math.cos(ekf.x[2]), math.sin(ekf.x[2])
            world = np.column_stack((moving[:, 0]*c - moving[:, 1]*s + ekf.x[0],
                                     moving[:, 0]*s + moving[:, 1]*c + ekf.x[1]))
            self.clouds.append(world.astype(np.float32))
        # A subsequent relative scan must be anchored to the final corrected
        # estimate, never to the pre-update pose used to initialize matching.
        # Otherwise the previous yaw innovation is silently reintroduced.
        if self.relative_scans.reference_updated:
            self.relative_scans.reference_pose = ekf.x.copy()
