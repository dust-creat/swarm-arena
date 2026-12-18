# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Live body-frame corridor geometry for the single red navigation controller.

No simulator map truth or global pose is used in the fit: points come from the
current Lidar frame. If two robust, roughly parallel walls are unavailable,
leave steering to the same ordinary goal tracker and reactive collision guard.
"""
from __future__ import annotations

import math
import numpy as np

from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR


def _fit_side(s, lateral):
    if len(s) < 8 or np.ptp(s) < 28.:
        return None
    # Axial wall model: lateral = intercept + slope * forward.
    design = np.column_stack((np.ones(len(s)), s))
    fit = np.linalg.lstsq(design, lateral, rcond=None)[0]
    residual = np.abs(lateral - design @ fit)
    inliers = residual < 7.5  # 2.5 px measured beam noise, ~3 sigma
    if np.count_nonzero(inliers) < 8 or np.ptp(s[inliers]) < 28.:
        return None
    fitted = np.linalg.lstsq(design[inliers], lateral[inliers], rcond=None)[0]
    error = np.median(np.abs(lateral[inliers] - design[inliers] @ fitted))
    if error > 3.5 or abs(fitted[1]) > .65:
        return None
    # A long fitted line need not be a wall at the drone's *present* station.
    # Rays may hit two collinear wall sections on either side of a doorway:
    # least-squares then bridges the empty gap, and the paired-wall tracker
    # cancels the perpendicular goal command exactly where a turn is possible.
    # Only constrain the body's lateral movement when actual wall returns
    # support the fitted surface within the same 11.5px footprint as routing.
    # The live collision shield remains responsible for wall endpoints ahead.
    if np.count_nonzero(np.abs(s[inliers]) <= 11.5) < 3:
        return None
    return float(fitted[0]), float(fitted[1]), float(np.min(s[inliers])), float(np.max(s[inliers]))


def corridor_from_lidar(distances, angles, direction, detections=(), *, allow_single=False):
    """Return stable parallel sidewalls around a desired *body* direction.

    Only beam endpoints and angles are used. Object-detection beams are
    excluded, because a teammate or bomb is not a corridor wall.
    """
    try:
        ranges = np.asarray(distances, dtype=float)
        bearings = np.asarray(angles, dtype=float)
        t = np.asarray(direction, dtype=float)
        if (ranges.ndim != 1 or bearings.shape != ranges.shape
                or t.shape != (2,) or not np.isfinite(t).all()
                or np.linalg.norm(t) < .1):
            return None
        t = t / np.linalg.norm(t)
    except (TypeError, ValueError):
        return None
    n = np.array([-t[1], t[0]])
    valid = (np.isfinite(ranges) & np.isfinite(bearings)
             & (ranges > 5.) & (ranges < MAX_RANGE_LIDAR_SENSOR - 15.0))
    for obj in detections or ():
        if (getattr(obj, 'kind', None) not in ('DRONE','BOMB','DISPOSAL_CENTER')
                or not math.isfinite(float(getattr(obj, 'distance', math.nan)))
                or not math.isfinite(float(getattr(obj, 'angle', math.nan)))):
            continue
        diff = (bearings - float(obj.angle) + math.pi) % (2 * math.pi) - math.pi
        valid &= ~((np.abs(diff) < .2) &
                   (np.abs(ranges - float(obj.distance)) < 28.))
    pts = np.column_stack((ranges*np.cos(bearings), ranges*np.sin(bearings)))
    along, lateral = pts @ t, pts @ n
    available = valid & (np.abs(along) < 85.) & (np.abs(lateral) < 95.)
    # Do not fit an obstacle directly ahead or a low-clearance collision as a
    # *side* wall. The collision shield still protects these points.
    left = available & (lateral > 5.)
    right = available & (lateral < -5.)
    L = _fit_side(along[left], lateral[left])
    R = _fit_side(along[right], lateral[right])
    # A segment entirely behind the drone must not be used as a continuing
    # corridor wall. This occurs precisely at a wall endpoint/maze doorway:
    # the old fit could keep chasing a ghost centreline past the opening.
    # Do not drop a wall while its endpoint is still in front: doing that
    # before the endpoint is passed lets the ordinary 26px shield brake
    # against a physically present side wall in a 26px corridor.
    if L is not None and L[3] <= 0.:
        L = None
    if R is not None and R[3] <= 0.:
        R = None
    paired = L is not None and R is not None
    if not paired and (not allow_single or (L is None and R is None)):
        return None
    if paired and abs(L[1] - R[1]) > .18:
        return None
    left_dist = L[0] if L is not None else math.inf
    right_dist = -R[0] if R is not None else math.inf
    width = left_dist + right_dist
    if (left_dist < 5. or right_dist < 5.
            or (paired and (width < 22. or width > 95.))):
        return None
    # A single visible side wall is enough to maintain a local physical
    # clearance constraint through doorways and wall endpoints. It is NOT
    # enough to infer a corridor centre or to force continued wall following.
    slope = .5*(L[1]+R[1]) if paired else (L[1] if L is not None else R[1])
    tangent = t + slope*n
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    # Refitted normal distances and heading form a coherent local frame.
    return dict(tangent=tangent, normal=normal,
                left=left_dist / math.sqrt(1+slope*slope),
                right=right_dist / math.sqrt(1+slope*slope),
                paired=paired, left_line=L, right_line=R,
                fit_t=t, fit_n=n)


def local_desired_velocity(goal_body, speed, corridor, odometry=None):
    """Follow local wall tangent; close the lateral error directly from Lidar."""
    goal_body = np.asarray(goal_body, dtype=float)
    norm = np.linalg.norm(goal_body)
    if norm <= 1.e-6:
        return np.zeros(2)
    ordinary = goal_body/norm*float(speed)
    if corridor is None:
        return ordinary
    tangent, normal = corridor['tangent'], corridor['normal']
    # Signed projection supports safe reverse travel as well as forward
    # motion; an inaccurate world-frame waypoint must never demand sideways
    # thrust through a physically observed wall.
    along_speed = float(ordinary @ tangent)
    lateral_speed = 0.
    if odometry is not None:
        try:
            if (len(odometry) >= 2 and np.all(np.isfinite(odometry[:2]))):
                # The measured bearing is in current body coordinates; use
                # direct projection instead of accumulated EKF heading.
                displacement = float(odometry[0])*np.array([
                    math.cos(float(odometry[1])),math.sin(float(odometry[1]))])
                lateral_speed = float(displacement @ normal)
        except (ValueError, TypeError):
            pass
    if corridor.get('paired', True):
        center_error = (corridor['right']-corridor['left'])/2.
        correction = float(np.clip(-.30*center_error-.28*lateral_speed,-3.5,3.5))
        return tangent * along_speed + normal * correction
    # Do not hallucinate a centreline when one wall ends. Preserve the
    # waypoint's lateral command when clearance permits, while limiting
    # velocity toward the ONE wall we actually observe. This gives a smooth
    # transition from corridor to open space instead of reverting abruptly
    # to an unconstrained global-pose tracker right beside a wall.
    sideways = float(ordinary @ normal)
    for side, distance in ((1., corridor['left']), (-1., corridor['right'])):
        if not math.isfinite(distance):
            continue
        if distance > 65.:
            continue
        permitted = max(0., .42*(distance-14.)-side*lateral_speed*.20)
        inward = side*sideways
        if inward > permitted:
            sideways -= side*(inward-permitted)
        if distance < 19.:
            sideways -= side*min(2.5, .38*(19.-distance))
    return tangent*along_speed + normal*sideways


def is_side_wall_beam(corridor, distance, angle):
    """Identify beam returns explained by the two fitted side surfaces."""
    if corridor is None or not (math.isfinite(distance) and math.isfinite(angle)):
        return False
    point = distance*np.array([math.cos(angle),math.sin(angle)])
    s = float(point @ corridor['fit_t'])
    v = float(point @ corridor['fit_n'])
    if abs(s) > 85.:
        return False
    for line in (corridor['left_line'], corridor['right_line']):
        if line is None:
            continue
        a,b=line[:2]
        if abs(v-(a+b*s)) <= 10.:
            return True
    return False
