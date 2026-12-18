# SPDX-FileCopyrightText: 2026 TeamMystery (dust-creat), SwarmArena red-side algorithm contributions, https://github.com/dust-creat/swarm-arena
# SPDX-License-Identifier: MIT
# See LICENSE for the complete copyright and permission notices.

"""Sensor-only controller adapted from the user's blue_swarm1/core.py.

Units: pixels, radians, environment steps. A force command is NOT a velocity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import heapq
import math
import time
import numpy as np

from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR

from .jps_x import JPSXPlanner
from .continuous_route import FineClearanceRoute
from .local_motion import corridor_from_lidar, local_desired_velocity, is_side_wall_beam
from .planning_schedule import ObservedClock

OPTIONS = ("EXPLORE", "INSPECT", "SERVICE_BOMB", "RETURN_SAFE", "RELOCALIZE")
FEATURE_SIZE = 32


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def finite(v, size=None):
    return v is not None and (size is None or np.size(v) == size) and np.all(np.isfinite(v))


@dataclass
class Detection:
    kind: str
    distance: float
    angle: float
    grasped: bool = False


@dataclass
class Observation:
    t: int
    gps: object = None
    compass: object = None
    odom: object = None
    lidar: object = None
    angles: object = None
    detections: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    loaded: bool = False
    health: float = 50
    reward: float = 0
    comm_ok: bool = True
    walltime: float = 0


class PoseEKF:
    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.diag([100., 100., .1])
        self.velocity = np.zeros(2)
        self.initialized = False
        self.last_t = -1
        self.last_odom_t = -2
        # Simulator GPS/compass noise is AR(1), not fresh independent noise.
        # Keep pose/bias cross-covariance while exposing the original x/P API.
        self.sensor_bias = np.zeros(3)
        self.sensor_bias_variance = np.diag([25., 25., math.radians(4.)**2])
        self.bias_cov = self.sensor_bias_variance.copy()
        self.pose_bias_cov = np.zeros((3, 3))

    def update(self, o):
        if o.t == self.last_t:
            return
        previous = self.x.copy()
        transition = np.eye(3)
        initializing = not self.initialized
        if not self.initialized:
            if not finite(o.gps, 2) or not finite(o.compass, 1):
                return
            self.x[:] = [*o.gps, o.compass]
            self.initialized = True
            previous = self.x.copy()
            # The first measured pose and sensor bias have opposite errors.
            self.P = self.sensor_bias_variance.copy()
            self.bias_cov = self.sensor_bias_variance.copy()
            self.pose_bias_cov = -self.sensor_bias_variance.copy()
        elif finite(o.odom, 3) and self.last_odom_t == o.t - 1:
            d, a, dtheta = o.odom
            if abs(d) < 60 and abs(dtheta) < 1:
                theta = self.x[2] + a
                J = np.eye(3)
                J[0, 2], J[1, 2] = -d * math.sin(theta), d * math.cos(theta)
                self.x += [d * math.cos(theta), d * math.sin(theta), dtheta]
                # Propagate the actual three independent odometer noises.
                # The previous fixed diag(1,1,.002) exaggerated uncertainty
                # even for slow motion and shut off mapping after GPS loss.
                c, s = math.cos(theta), math.sin(theta)
                G = np.array([[c, -d*s, 0.], [s, d*c, 0.], [0., 0., 1.]])
                Q = np.diag([.2**2, math.radians(8)**2,
                             math.radians(1)**2])
                self.P = J @ self.P @ J.T + G @ Q @ G.T
                transition = J
        else:
            # Recovered multi-step odometry is consumed but never integrated twice.
            self.x[:2] += self.velocity
            self.P += np.diag([1., 1., .002])
        if not initializing:
            # Disabled sensors do not advance their AR noise state.
            gps_rho = .98 if finite(o.gps, 2) else 1.
            compass_rho = .98 if finite(o.compass, 1) else 1.
            rho = np.array([gps_rho, gps_rho, compass_rho])
            self.sensor_bias *= rho
            self.pose_bias_cov = (transition @ self.pose_bias_cov) * rho[None, :]
            self.bias_cov = (rho[:, None]*self.bias_cov*rho[None, :]
                             + np.diag((1-rho*rho)*np.diag(self.sensor_bias_variance)))
        if finite(o.gps, 2):
            H = np.array([[1., 0, 0], [0, 1., 0]])
            residual = np.asarray(o.gps) - self.x[:2] - self.sensor_bias[:2]
            self._correct_joint(H, H, residual, np.eye(2) * 1.e-6)
        if finite(o.compass, 1):
            H = np.array([[0., 0., 1.]])
            residual = np.array([wrap(o.compass-self.x[2]-self.sensor_bias[2])])
            self._correct_joint(H, H, residual, np.array([[1.e-8]]))
        self.x[2] = wrap(self.x[2])
        if finite(o.odom, 3) and self.last_odom_t == o.t - 1 and o.odom[0] < 60:
            v = o.odom[0] * np.array([math.cos(previous[2]+o.odom[1]), math.sin(previous[2]+o.odom[1])])
            self.velocity = .55 * self.velocity + .45 * v
        else:
            self.velocity *= .8
        self.last_odom_t = o.t if finite(o.odom, 3) else -2
        self.last_t = o.t

    def correct(self, H, residual, R):
        self._correct_joint(H, np.zeros_like(H), residual, R)

    def _correct_joint(self, pose_H, bias_H, residual, R):
        covariance = np.block([[self.P, self.pose_bias_cov],
                               [self.pose_bias_cov.T, self.bias_cov]])
        H = np.hstack((pose_H, bias_H))
        innovation = H @ covariance @ H.T + R
        K = np.linalg.solve(innovation, H @ covariance).T
        delta = K @ residual
        self.x += delta[:3]
        self.sensor_bias += delta[3:]
        I = np.eye(6) - K @ H
        covariance = I @ covariance @ I.T + K @ R @ K.T
        covariance = .5 * (covariance + covariance.T)
        self.P = covariance[:3, :3].copy()
        self.pose_bias_cov = covariance[:3, 3:].copy()
        self.bias_cov = covariance[3:, 3:].copy()
        # Correlated GPS measurements cannot drive uncertainty to zero.
        self.P[0, 0] = max(4., self.P[0, 0])
        self.P[1, 1] = max(4., self.P[1, 1])


class BeliefGrid:
    def __init__(self, size, cell=25):
        self.size, self.cell = np.asarray(size, float), cell
        self.shape = (math.ceil(size[1]/cell), math.ceil(size[0]/cell))
        self.logodds = np.zeros(self.shape, np.float32)
        self.seen = np.zeros(self.shape, np.int32)
        self.coverage = np.zeros(self.shape, np.float32)
        self.bomb_probability = np.full(self.shape, .05, np.float32)
        self.dirty = set()
        self.candidate_scores = np.empty(0)
        self.planning_stats = {"calls": 0, "seconds": 0., "search_calls": 0, "search_seconds": 0.}
        self._wall_signature = None
        self._inflation_cache = {}
        self.last_astar_status = "unreachable"
        self._jps_x = JPSXPlanner(self)
        self._fine_route = FineClearanceRoute(self)
        self.last_refined = False
        self.disposal_bbox = None
        self._disposal_mask_cache = np.zeros(self.shape, dtype=bool)

    DISPOSAL_CLEARANCE = 14.0

    def set_disposal_bbox(self, bbox):
        """Exclude the observed disposal-center rectangle from navigation."""
        if not (isinstance(bbox, (tuple, list)) and len(bbox) == 4):
            return
        try:
            x0, y0, x1, y1 = map(float, bbox)
        except (TypeError, ValueError, OverflowError):
            return
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            return
        incoming = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if self.disposal_bbox is not None:
            old = self.disposal_bbox
            incoming = (min(old[0], incoming[0]), min(old[1], incoming[1]),
                        max(old[2], incoming[2]), max(old[3], incoming[3]))
        if incoming == self.disposal_bbox:
            return
        self.disposal_bbox = incoming
        x0, y0, x1, y1 = incoming
        margin = self.DISPOSAL_CLEARANCE
        yy, xx = np.ogrid[:self.shape[0], :self.shape[1]]
        px = (xx + .5) * self.cell - self.size[0] / 2
        py = (yy + .5) * self.cell - self.size[1] / 2
        self._disposal_mask_cache = (
            (px >= x0 - margin) & (px <= x1 + margin)
            & (py >= y0 - margin) & (py <= y1 + margin)
        )

    def disposal_mask(self):
        return self._disposal_mask_cache

    def index(self, p):
        x=math.floor((float(p[0])+self.size[0]/2)/self.cell)
        y=math.floor((float(p[1])+self.size[1]/2)/self.cell)
        return max(0,min(self.shape[0]-1,y)),max(0,min(self.shape[1]-1,x))

    def point(self, c):
        return (np.array([c[1]+.5, c[0]+.5])*self.cell-self.size/2)

    def ray_cells(self, a, b):
        a=np.asarray(a); delta=np.asarray(b)-a
        n=max(1,math.ceil(np.linalg.norm(delta)/(self.cell*.45)))
        points=a+delta*np.arange(n+1)[:,None]/n
        cells=np.floor((points+self.size/2)/self.cell).astype(int)
        cells[:,0]=np.clip(cells[:,0],0,self.shape[1]-1)
        cells[:,1]=np.clip(cells[:,1],0,self.shape[0]-1)
        return list(dict.fromkeys((y,x) for x,y in cells.tolist()))

    def segment_clear(self, start, goal, mask):
        cells=self.ray_cells(start,goal)
        for a,b in zip(cells,cells[1:]):
            if mask[b]:
                return False
            if a[0]!=b[0] and a[1]!=b[1] and (mask[a[0],b[1]] or mask[b[0],a[1]]):
                return False
        return True

    @staticmethod
    def placed_bomb_beams(o, pose):
        """LiDAR endpoints on confirmed non-colliding placements are not walls."""
        positions = getattr(o, "placed_bombs", ())
        if not positions:
            return np.zeros(len(o.lidar), dtype=bool)
        bearings = np.asarray(o.angles) + float(pose[2])
        hits = np.column_stack((
            pose[0] + np.asarray(o.lidar) * np.cos(bearings),
            pose[1] + np.asarray(o.lidar) * np.sin(bearings),
        ))
        return np.any(np.sum((hits[:, None] - np.asarray(positions)[None]) ** 2,
                             axis=2) <= 20. ** 2, axis=1)

    def update(self, o, pose):
        if not finite(o.lidar) or not finite(o.angles) or len(o.lidar) != len(o.angles):
            return
        p, theta = pose[:2], pose[2]
        # The disposal rectangle is solid. Navigation must go around it; only
        # the final, currently sensed contact controller may approach its edge.
        dynamic = [d for d in (o.detections or []) if d.kind in ("BOMB", "DRONE")]
        red_bomb_beams = getattr(o, "red_bomb_beams", None)
        if red_bomb_beams is None or np.size(red_bomb_beams) != len(o.lidar):
            red_bomb_beams = np.zeros(len(o.lidar), dtype=bool)
        # Treat max-range/no-return rays as free-space evidence, not walls.
        # The simulator adds ~2.5 px Gaussian Lidar noise. A 10 px margin
        # suppresses false hits from negative noise on an open ray.
        max_range = float(MAX_RANGE_LIDAR_SENSOR)
        hit_limit = max_range - 10.0
        for k in range(0, len(o.lidar), 3):
            distance, angle = float(o.lidar[k]), float(o.angles[k])
            if not math.isfinite(distance) or distance <= 0:
                continue
            is_hit = distance < hit_limit
            distance = min(distance, max_range)
            direction = np.array([math.cos(theta+angle), math.sin(theta+angle)])
            cells = self.ray_cells(p, p+distance*direction)
            is_dynamic = any(abs(wrap(angle-d.angle)) < .12 and abs(distance-d.distance) < 32 for d in dynamic)
            if len(cells)>1:
                free=np.asarray(cells if red_bomb_beams[k] else cells[:-1],int)
                ys,xs=free[:,0],free[:,1]
                self.logodds[ys,xs]=np.maximum(-4.,self.logodds[ys,xs]-.5)
                self.seen[ys,xs]=o.t
                self.dirty.update(cells if red_bomb_beams[k] else cells[:-1])
                # Same measurement model, batched instead of Python per-cell loops.
                px=(xs+.5)*self.cell-self.size[0]/2
                py=(ys+.5)*self.cell-self.size[1]/2
                if o.detections is not None:
                    # Lidar beams are denser than semantic rays. Long lidar
                    # visibility alone cannot certify that a small bomb was seen.
                    inside=(px-p[0])**2+(py-p[1])**2<95**2
                    cy,cx=ys[inside],xs[inside]
                    self.coverage[cy,cx]=np.minimum(1.,self.coverage[cy,cx]+.15)
                    self.bomb_probability[cy,cx]*=.99
            if is_hit and not (is_dynamic or red_bomb_beams[k]):
                c = cells[-1]
                self.logodds[c] = min(4., self.logodds[c]+.9)
                self.seen[c] = o.t
                self.dirty.add(c)
        c = self.index(p)
        self.logodds[c] = -4
        self.seen[c] = o.t

    def blocked(self, loaded=False):
        """One occupancy policy for every unloaded task and goal.

        Physical clearance is measured to occupied *cell boundaries*; in
        directly observed free space use the hull + 1.5 px local margin.
        Unknown cells near known walls retain a slightly wider 16 px margin.
        The latter is confidence-based, not a narrow-route state machine.
        """
        if loaded:
            mask = self.inflated(42.)
        else:
            mask = self.inflated(11.5)
            near_unseen_wall = self.inflated(16.)
            known_free = (self.seen > 0) & (self.logodds < -.3)
            mask |= near_unseen_wall & ~known_free
        mask |= self.disposal_mask()
        return mask

    def inflated(self, margin):
        """Keep centres whose minimum distance to an occupied square is small.

        Raster-wall cell footprints occupy a whole ``cell x cell`` square.
        The old centre-to-centre disk returned *no* neighbour for margin=12
        on a 12.5 px grid, which could label colliding paths as free.
        """
        walls = self.logodds > .7
        signature = np.packbits(walls).tobytes()
        if signature != self._wall_signature:
            self._wall_signature = signature
            self._inflation_cache.clear()
        if margin in self._inflation_cache:
            return self._inflation_cache[margin].copy()
        out = walls.copy()
        radius = math.ceil(float(margin) / self.cell + .5)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                edge_y = max(0., abs(dy) - .5) * self.cell
                edge_x = max(0., abs(dx) - .5) * self.cell
                if edge_x * edge_x + edge_y * edge_y > margin * margin:
                    continue
                sy0, sy1 = max(0, -dy), min(self.shape[0], self.shape[0]-dy)
                sx0, sx1 = max(0, -dx), min(self.shape[1], self.shape[1]-dx)
                out[sy0+dy:sy1+dy, sx0+dx:sx1+dx] |= walls[sy0:sy1, sx0:sx1]
        out[0, :], out[-1, :], out[:, 0], out[:, -1] = True, True, True, True
        self._inflation_cache[margin] = out.copy()
        return out

    def empty_narrow_mask(self):
        """Compatibility alias; all unloaded stages use the same mask now."""
        return self.blocked(False)

    def cargo_mask(self, heading, bearing):
        """Body and one payload, for translations at a fixed sensed heading."""
        mask=self.inflated(26.)
        payload=self.inflated(16.)
        yy,xx=np.indices(self.shape)
        angle=heading+bearing
        cy=yy+math.floor(.5+28*math.sin(angle)/self.cell)
        cx=xx+math.floor(.5+28*math.cos(angle)/self.cell)
        inside=(cy>=0)&(cy<self.shape[0])&(cx>=0)&(cx<self.shape[1])
        mask|=~inside|payload[np.clip(cy,0,self.shape[0]-1),np.clip(cx,0,self.shape[1]-1)]
        return mask

    def avoid_mask(self, start, avoid):
        """Temporary route exclusions, kept separate from sensed occupancy."""
        mask = np.zeros(self.shape, bool)
        if not avoid:
            return mask
        yy, xx = np.ogrid[:self.shape[0], :self.shape[1]]
        px = (xx+.5)*self.cell-self.size[0]/2
        py = (yy+.5)*self.cell-self.size[1]/2
        for point, radius in avoid:
            mask |= (px-point[0])**2+(py-point[1])**2 <= radius**2
        # A failed approach must not virtually imprison the current footprint.
        mask &= (px-start[0])**2+(py-start[1])**2 > (2.5*self.cell)**2
        return mask

    def astar(self, start, goal, loaded=False, limit=5000, narrow=False,
              avoid=(), allow_narrow=True, footprint=None, approach=False):
        started = time.perf_counter()
        try:
            return self._astar(start, goal, loaded, limit, narrow, avoid,
                               allow_narrow, footprint, approach)
        finally:
            self.planning_stats['calls'] += 1
            self.planning_stats['seconds'] += time.perf_counter()-started

    def stable_astar(self, start, goal, limit=5000, approach=True):
        from .stable_navigation import stable_path
        return stable_path(self, start, goal, limit, approach)

    def _astar(self, start, goal, loaded=False, limit=5000, narrow=False,
               avoid=(), allow_narrow=True, footprint=None, approach=False):
        """JPS-X coarse topology + common-geometry subcell route refinement.

        Historical keyword parameters are accepted for other call sites, but
        empty-drone missions never switch to a separate narrow-motion state.
        """
        self.last_refined = False
        path = self._jps_x.plan(start, goal, loaded, limit, narrow, avoid,
                                False if not loaded else allow_narrow,
                                footprint, approach)
        status = self.last_astar_status
        if (loaded or footprint is not None or narrow or avoid
                or (path and np.linalg.norm(np.asarray(path[-1])-goal) <= 30.)
                or status == 'limit'):
            return path
        # Only when coarse cell centres cannot represent a route: use the
        # same body clearance at subcell lattice nodes. A 'limit' requires
        # more coarse search budget, not another geometry interpretation.
        refined, refined_status = self._fine_route.plan(
            start, goal, limit=max(3000, min(16000, limit*2)), approach=approach)
        if refined and (not path or
                        np.linalg.norm(refined[-1]-goal) <
                        np.linalg.norm(np.asarray(path[-1])-goal)-1.):
            self.last_refined = True
            self.last_astar_status = refined_status
            return refined
        self.last_astar_status = status
        return path

    def continuous_segment_clear(self, start, goal, margin=11.5):
        """Check a swept disk against occupied cell squares, not cell centres.

        Used for shortcutting refined paths. It deliberately cannot read
        simulator true obstacles; only measured log-odds enter the query.
        """
        a, b = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        distance = np.linalg.norm(b-a)
        if not np.isfinite(distance):
            return False
        count = max(1, math.ceil(distance / (self.cell/4.)))
        locations = a[None,:] + (b-a)[None,:] * np.linspace(0,1,count+1)[:,None]
        bounds_min = np.minimum(a,b)-margin-self.cell
        bounds_max = np.maximum(a,b)+margin+self.cell
        y0,x0 = self.index(bounds_min)
        y1,x1 = self.index(bounds_max)
        wall_y, wall_x = np.nonzero((self.logodds[y0:y1+1,x0:x1+1]>.7)
                                      | self.disposal_mask()[y0:y1+1,x0:x1+1])
        if len(wall_y):
            left = (wall_x+x0)*self.cell-self.size[0]/2.
            bottom = (wall_y+y0)*self.cell-self.size[1]/2.
            dx = np.maximum(np.maximum(left[None,:]-locations[:,0,None],
                                      locations[:,0,None]-(left+self.cell)[None,:]),0.)
            dy = np.maximum(np.maximum(bottom[None,:]-locations[:,1,None],
                                      locations[:,1,None]-(bottom+self.cell)[None,:]),0.)
            if np.any(dx*dx+dy*dy <= margin*margin):
                return False
        return (np.all(locations[:,0] >= -self.size[0]/2+margin)
                and np.all(locations[:,0] <= self.size[0]/2-margin)
                and np.all(locations[:,1] >= -self.size[1]/2+margin)
                and np.all(locations[:,1] <= self.size[1]/2-margin))

    def candidates(self, position, identifier, team_size, peers, t, rejected,
                   candidate_region=None):
        # Optional hard region ownership is used by the red place-mode fleet.
        # Region tuple: (xmin, ymin, xmax, ymax, include_inside).
        region = candidate_region
        blocked = self.blocked()
        free = (self.logodds < -.3) & ~blocked
        unknown = self.seen == 0
        frontier = np.zeros(self.shape, bool)
        frontier[1:] |= unknown[:-1]
        frontier[:-1] |= unknown[1:]
        frontier[:, 1:] |= unknown[:, :-1]
        frontier[:, :-1] |= unknown[:, 1:]
        choices = np.argwhere(free & (frontier | (self.coverage < .65)))
        if region is not None and len(choices):
            xmin, ymin, xmax, ymax, include_inside = region
            px = (choices[:, 1] + .5) * self.cell - self.size[0] / 2
            py = (choices[:, 0] + .5) * self.cell - self.size[1] / 2
            inside = ((px >= xmin) & (px <= xmax) &
                      (py >= ymin) & (py <= ymax))
            choices = choices[inside if include_inside else ~inside]
        scores = []
        for y, x in choices[::max(1, len(choices)//300)]:
            c = int(y), int(x)
            if rejected.get(c, -1) > t:
                continue
            p = self.point(c)
            d = np.linalg.norm(p-position)
            if d < 45:
                continue
            gain = float(np.mean(unknown[max(0,y-3):y+4, max(0,x-3):x+4]))
            # Soft angular responsibility, releasable at any time.
            sector = (math.atan2(p[1], p[0])+math.pi)/(2*math.pi)*team_size
            partition = min(abs(sector-identifier), team_size-abs(sector-identifier))
            crowd = sum(100/(1+np.linalg.norm(p-np.asarray(v['goal']))/50)
                        for v in peers.values() if v.get('goal') is not None)
            score = 180*gain+60*(1-self.coverage[c])-d*.16-partition*12-crowd
            scores.append((score, c))
        # Sensor coverage missions also include unseen tiles, including the rim.
        # They rely only on map bounds, not on hidden walls or bomb coordinates.
        # Stable ownership and a small stride prevent every drone choosing the
        # same nearby frontier while distant corners remain unvisited.
        tile=0
        rows=sorted(set(range(2,self.shape[0]-2,4))|{self.shape[0]-3})
        cols=sorted(set(range(2,self.shape[1]-2,4))|{self.shape[1]-3})
        rim=([(rows[0],x) for x in cols]+[(y,cols[-1]) for y in rows[1:]]+
             [(rows[-1],x) for x in reversed(cols[:-1])]+[(y,cols[0]) for y in reversed(rows[1:-1])])
        rim_owners={c:min(team_size-1,k*team_size//len(rim)) for k,c in enumerate(rim)}
        for y in rows:
            for x in cols:
                owner=tile%max(1,team_size); tile+=1
                c=y,x
                if self.coverage[c]>=.75 or blocked[c] or rejected.get(c,-1)>t:
                    continue
                p=self.point(c)
                if region is not None:
                    xmin, ymin, xmax, ymax, include_inside = region
                    inside = xmin <= p[0] <= xmax and ymin <= p[1] <= ymax
                    if inside != include_inside:
                        continue
                d=np.linalg.norm(p-position)
                if d<35:
                    continue
                edge=min(y,x,self.shape[0]-1-y,self.shape[1]-1-x)<=6
                crowd=sum(100/(1+np.linalg.norm(p-np.asarray(v['goal']))/50)
                          for v in peers.values() if v.get('goal') is not None)
                boundary_bonus=210 if rim_owners.get(c)==identifier else 0
                score=190*(1-self.coverage[c])+float(edge)*45-d*.08-crowd*.3+(30 if owner==identifier else 0)+boundary_bonus
                scores.append((score,c))
        selected = sorted(scores, reverse=True)[:15]
        self.candidate_scores = np.asarray([score for score, _ in selected])
        return [self.point(c) for _, c in selected]

    def deltas(self, t, maximum=100):
        # Current packet carries fresh evidence only, not arbitrary stale tiles.
        cells = sorted(self.dirty, key=lambda c: self.seen[c], reverse=True)[:maximum]
        self.dirty.difference_update(cells)
        return [[*c, float(self.logodds[c]), float(self.coverage[c]), int(self.seen[c])] for c in cells]

    def merge(self, rows):
        if not rows:
            return
        try:
            data=np.asarray(rows[:100],dtype=float)
        except (TypeError,ValueError):
            data=np.asarray([row for row in rows[:100] if len(row)==5 and finite(row)],dtype=float)
        if data.ndim!=2 or data.shape[1]!=5:
            return
        # Validate/clip a packet in two array operations, rather than hundreds
        # of tiny NumPy calls per neighbor. Preserve newest-wins for duplicates.
        valid=np.all(np.isfinite(data),axis=1)
        data=data[valid]
        data[:,2:4]=np.clip(data[:,2:4],[-4.,0.],[4.,1.])
        for y,x,odds,cover,stamp in data:
            c=int(y),int(x)
            if 0<=c[0]<self.shape[0] and 0<=c[1]<self.shape[1] and stamp>self.seen[c]:
                self.logodds[c],self.coverage[c],self.seen[c]=odds,cover,stamp


class Target:
    def __init__(self, key, p, t):
        self.key, self.t = key, t
        self.x = np.array([*p, 0., 0.])
        self.P = np.diag([25., 25., 4., 4.])

    def update(self, p, t):
        dt = max(1, min(10, t-self.t))
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        predicted = F@self.x
        P = F@self.P@F.T+np.diag([2.,2.,.1,.1])
        H = np.array([[1.,0,0,0],[0,1.,0,0]])
        K = P@H.T@np.linalg.inv(H@P@H.T+np.eye(2)*30)
        self.x = predicted+K@(p-predicted[:2])
        self.P = (np.eye(4)-K@H)@P
        self.x[2:] = np.clip(self.x[2:], -3., 3.)
        self.t = t


class Controller:
    def __init__(self, identifier, size, team_size, config, policy=None):
        self.id, self.team_size, self.config = identifier, team_size, config
        self.ekf = PoseEKF()
        self.grid = BeliefGrid(size, config.get('cell_size',25))
        self.policy = policy
        # The submission's existing candidate actor can rank exploration goals.
        # It cannot select service, cargo, docking or recovery actions.
        self.search_selector = None
        self.targets, self.peers, self.rejected = {}, {}, {}
        self.target_counter = 0
        self.home = None
        self.center = None
        self.option, self.stage = 'EXPLORE', 'INIT'
        self.goal = None
        self.path = []
        self.target = None
        self.last_decision = -1000
        self.last_plan = -1000
        self.t = -1
        self.o = None
        self.loaded_before = False
        self.settle_until = 0
        self.peer_ack = []
        self.events = deque(maxlen=5000)
        self.history = deque(maxlen=250)
        self.progress = deque(maxlen=35)
        self.shield_count = 0
        self.last_packet = None
        self.last_action = np.zeros(2)
        self._passing = None
        self.last_mask = [True, True, False, False, True]
        self.features = np.zeros(FEATURE_SIZE)
        self.decision_hook = None
        self.completed = deque(maxlen=32)
        self.delivery_stall = 0
        self.sweep_until = 0
        self.plan_retry_at = 0
        self.wait_reason = ''
        self.absent = deque(maxlen=32)
        self.missing_since = {}
        self.scan_until=0
        self.scan_point=None
        self.narrow_route=False
        self.cargo_exit=[]
        self.cargo_exit_until=0
        self.cargo_progress=deque(maxlen=max(35,int(config.get('cargo_stall_steps',60))))
        self.cargo_avoid=deque(maxlen=6)
        self.cargo_wide_until=0
        self.cargo_recovery_at=-1000
        self.cargo_failed_goal=None
        self.cargo_heading=0.
        self.payload_bearing=0.
        self.grasp_bearing=0.
        self.grasp_point=None
        self.cargo_records={}
        self.claim_since=-1000
        self.claim_bid=math.inf
        self.disposal_boundary=np.empty((0,4))
        self.dock_slot=None
        self.dock_bid=math.inf
        self.dock_entered=False
        self.dock_plan_at=-1000
        self.failed_docks=[]
        self.holding_goal=None
        self.holding_plan_at=-1000
        self.clear_exit_surface=None
        self.clear_exit_until=0
        self.dock_started=0
        self.dock_seen=-1000
        self.dock_contact_steps=0
        self.dock_sweep_sign=1 if identifier%2 else -1
        self.map_updated=-1000
        self._wall_clock = ObservedClock()
        self.step_rate=None

    def remaining_steps(self):
        """Estimate useful work under BOTH official limits; never change clocks."""
        # The first actual frame establishes the clock origin. Never infer
        # sim speed from a synthetic (step=0, walltime=0) startup sample.
        return self._wall_clock.available_steps(
            self.t, self.config.get('max_steps', 2000), self.o.walltime,
            self.config.get('walltime_limit'))

    def contact_beams(self, distances, angles, kinds):
        """Match only currently sensed task objects, including range agreement."""
        hits=[d for d in (self.o.detections or []) if d.kind in kinds and not d.grasped
              and finite((d.distance,d.angle),2)]
        if not hits:
            return np.zeros(len(distances),bool)
        difference=(angles[:,None]-np.asarray([d.angle for d in hits])+math.pi)%(2*math.pi)-math.pi
        return np.any((np.abs(difference)<.18)&
                      (np.abs(distances[:,None]-np.asarray([d.distance for d in hits]))<18),axis=1)

    def sweep_clear(self):
        if not finite(self.o.lidar) or not finite(self.o.angles):
            return False
        distances=np.asarray(self.o.lidar)
        contact=self.contact_beams(distances,np.asarray(self.o.angles),('DISPOSAL_CENTER',))
        return (not np.any((distances<55)&~contact) and
                not any(np.linalg.norm(np.asarray(v['p'])-self.ekf.x[:2])<85 for v in self.peers.values()))

    def dock_command(self, hits, was_docking):
        """Stay at a live disposal edge until contact disposes the held bomb.

        The center is solid. Arriving with a sideways payload can stop the body
        before the bomb touches it. Align first, then sweep with a small inward
        motion; keep the grasper on and let the official collision confirm it.
        """
        p=self.ekf.x[:2]
        hits=[d for d in hits if finite((d.distance,d.angle),2) and d.distance>0]
        hit=min(hits,key=lambda d:d.distance) if hits else None
        entering=(hit is not None and (hit.distance<95 or
                  (hit.distance<140 and np.linalg.norm(p-self.delivery_approach())<40)))
        if not entering and not was_docking:
            return None
        if not was_docking:
            self.dock_started=self.t
            self.dock_contact_steps=0
            self.sweep_until=0
            self.event('DOCK_BEGIN')
        self.stage='DOCK'
        self.dock_entered=True
        if hit is None:
            # A missed semantic frame must not send the carrier back to A*'s
            # stand-off point. Brake while waiting for fresh contact evidence.
            if self.t-self.dock_seen<=8 or self.o.detections is None:
                self.wait_reason='等待回收边缘重新进入传感器视野'
                command=self.track(p,True,1)
                command['rotation']=0.
                return command
            self.dock_entered=False
            self.stage='TRANSPORT'
            return None
        self.dock_seen=self.t
        direction=np.array([math.cos(self.ekf.x[2]+hit.angle),math.sin(self.ekf.x[2]+hit.angle)])
        self.goal=p+(hit.distance+12)*direction
        near=hit.distance<42
        self.dock_contact_steps=self.dock_contact_steps+1 if near else 0
        command=self.track(self.goal,True,1)
        clear=self.sweep_clear()
        yaw_error=wrap(hit.angle-self.payload_bearing)
        if clear:
            command['rotation']=float(np.clip(yaw_error*1.1,-.35,.35))
        if (near and self.dock_contact_steps>=8 and clear and
                (abs(yaw_error)<.4 or self.t-self.dock_started>90)):
            if self.t>=self.sweep_until:
                # Alternate short arcs rather than turning the payload away
                # indefinitely. There is no release/re-grasp cycle.
                self.sweep_until=self.t+24
                self.dock_sweep_sign*=-1
                self.event('DELIVERY_SWEEP')
            self.stage='DELIVERY_SWEEP'
            self.wait_reason='保持抓持，沿回收边缘小幅摆动交付'
            command['rotation']=.4*self.dock_sweep_sign
        # Retry globally only after a bounded local attempt, never on a single
        # noisy range or a transient missed semantic detection.
        if self.t-self.dock_started>int(self.config.get('dock_timeout',180)):
            if self.dock_slot is not None:
                self.failed_docks.append((self.dock_slot['surface'].copy(),self.t+120))
            self.event('DOCK_RETRY')
            self.dock_slot=None; self.dock_entered=False; self.dock_plan_at=0
            self.holding_goal=None; self.path=[]
            self.stage='TRANSPORT'
            return self.track(p,True,1)
        return command

    def remember_disposal(self, point, normal):
        if not finite(point,2) or not finite(normal,2) or np.linalg.norm(normal)<.5:
            return
        if np.any(np.abs(point)>self.grid.size/2):
            return
        normal=np.asarray(normal)/np.linalg.norm(normal)
        row=np.r_[point,normal]
        if len(self.disposal_boundary):
            distances=np.sum((self.disposal_boundary[:,:2]-point)**2,axis=1)
            index=int(np.argmin(distances))
            if distances[index]<20**2:
                self.disposal_boundary[index]=.9*self.disposal_boundary[index]+.1*row
                return
        self.disposal_boundary=np.vstack([self.disposal_boundary,row])[-64:]

    def boundary_normal(self, row):
        normal=row[2:]/max(.1,np.linalg.norm(row[2:]))
        nearby=self.disposal_boundary[np.linalg.norm(self.disposal_boundary[:,:2]-row[:2],axis=1)<85]
        if len(nearby)>=3:
            eigenvalues,vectors=np.linalg.eigh(np.cov(nearby[:,:2].T))
            if eigenvalues[-1]>100 and eigenvalues[-1]>6*max(1,eigenvalues[0]):
                tangent=vectors[:,-1]
                fitted=np.array([-tangent[1],tangent[0]])
                normal=fitted if fitted@normal>0 else -fitted
        # Noisy corner rays may give the fitted normal the wrong sign. With
        # observations from multiple edges, orient it away from their centroid.
        if len(self.disposal_boundary)>=4 and normal@(row[:2]-np.mean(self.disposal_boundary[:,:2],axis=0))<-10:
            normal=-normal
        return normal

    def dock_claim(self, message):
        claim=message.get('dock')
        if not isinstance(claim,dict) or not finite(claim.get('surface'),2):
            return None
        if message.get('stage')=='HOLDING' or not (message.get('loaded') or message.get('stage')=='CLEAR_EXIT'):
            return None
        if np.linalg.norm(np.asarray(message['p'])-claim['surface'])>250:
            return None
        return claim

    def dock_available(self, surface, taking=False):
        mine=(0 if self.dock_entered else 1,getattr(self,'arrival',self.t),self.id)
        for key,message in self.peers.items():
            claim=self.dock_claim(message)
            if claim is None or np.linalg.norm(np.asarray(claim['surface'])-surface)>100:
                continue
            priority=(0 if message.get('stage') in ('DOCK','DELIVERY_SWEEP','CLEAR_EXIT') else 1,
                      claim.get('since',message['t']),key)
            if taking or priority<mine or message.get('stage')=='CLEAR_EXIT':
                return False
        return True

    def select_dock(self):
        """Reserve a reachable boundary patch, rather than one global entrance."""
        p=self.ekf.x[:2]
        if self.dock_slot is not None and not self.dock_entered and len(self.disposal_boundary)>=4:
            centroid=np.mean(self.disposal_boundary[:,:2],axis=0)
            if self.dock_slot['normal']@(self.dock_slot['surface']-centroid)<-10:
                self.dock_slot=None
                self.dock_plan_at=self.t
        if self.dock_slot is not None and self.dock_available(self.dock_slot['surface']):
            return True
        # A carrier already beside a visible free edge needs no route to a
        # stand-off point behind itself. Reserve this actual contact patch.
        for hit in sorted((d for d in (self.o.detections or [])
                           if d.kind=='DISPOSAL_CENTER' and 0<d.distance<95),key=lambda d:d.distance):
            direction=np.array([math.cos(self.ekf.x[2]+hit.angle),math.sin(self.ekf.x[2]+hit.angle)])
            surface=p+hit.distance*direction
            if (self.dock_available(surface,taking=True) and
                    not any(until>self.t and np.linalg.norm(surface-q)<75 for q,until in self.failed_docks)):
                self.dock_slot=dict(surface=surface,normal=-direction,approach=surface-68*direction)
                self.dock_bid=hit.distance
                self.path=[]
                return True
        if self.t<self.dock_plan_at:
            return False
        self.dock_plan_at=self.t+18
        self.failed_docks=[(q,until) for q,until in self.failed_docks if until>self.t]
        blocked=self.grid.blocked(True)
        choices=[]
        for row in self.disposal_boundary:
            surface=row[:2]; normal=self.boundary_normal(row)
            approach=surface+normal*68
            if blocked[self.grid.index(approach)] or not self.dock_available(surface,taking=True):
                continue
            if any(np.linalg.norm(surface-q)<75 for q,_ in self.failed_docks):
                continue
            if np.any(np.abs(approach)>self.grid.size/2-45):
                continue
            choices.append((np.linalg.norm(approach-p),surface.copy(),normal,approach))
        for cost,surface,normal,approach in sorted(choices,key=lambda item:item[0])[:4]:
            path=self.cargo_plan(p,approach)
            if path:
                self.dock_slot=dict(surface=surface,normal=normal,approach=approach)
                self.dock_bid=cost
                self.dock_entered=False
                self.holding_goal=None
                self.path=path
                self.last_plan=self.t
                self.narrow_route=self.grid.last_narrow
                self.event('DOCK_RESERVED',surface=surface.tolist())
                return True
        return False

    def holding_position(self):
        p=self.ekf.x[:2]
        entry=self.dock_slot['approach'] if self.dock_slot is not None else self.delivery_approach()
        normal=self.dock_slot['normal'] if self.dock_slot is not None else (entry-self.center)/max(1,np.linalg.norm(entry-self.center))
        side=np.array([-normal[1],normal[0]])
        blocked=self.grid.blocked(True)
        def available(q):
            if np.any(np.abs(q)>self.grid.size/2-45) or blocked[self.grid.index(q)]: return False
            if np.linalg.norm(q-entry)<145 or self.rejected.get(self.grid.index(q),-1)>self.t: return False
            if any(np.linalg.norm(q-point)<radius for point,radius in self.active_cargo_avoid()): return False
            for key,msg in self.peers.items():
                if np.linalg.norm(q-msg['p'])<90: return False
                goal=msg.get('holding')
                if finite(goal,2) and np.linalg.norm(q-goal)<100 and (msg.get('arrival',self.t),key)<(getattr(self,'arrival',self.t),self.id): return False
                claim=self.dock_claim(msg)
                if claim is not None and np.linalg.norm(q-claim['surface'])<150: return False
            return True
        if self.holding_goal is not None and available(self.holding_goal):
            return self.holding_goal
        if self.t<self.holding_plan_at:
            return p.copy()
        self.holding_plan_at=self.t+18
        preferred=1 if self.id%2 else -1
        choices=[entry+normal*back+side*lateral for back in (130,210,290)
                 for lateral in (preferred*110,-preferred*110,preferred*210,-preferred*210,0)]
        choices.extend(np.asarray(q) for q in reversed(list(self.history)[::20]))
        for q in sorted((q for q in choices if available(q)),key=lambda q:np.linalg.norm(q-p))[:4]:
            path=self.cargo_plan(p,q)
            if path:
                self.holding_goal=q.copy(); self.path=path; self.last_plan=self.t
                self.narrow_route=self.grid.last_narrow
                return q
        self.holding_goal=None
        return p.copy()

    def exit_goal(self, surface, normal):
        p=self.ekf.x[:2]; side=np.array([-normal[1],normal[0]])
        blocked=self.grid.blocked(False)
        choices=[surface+normal*distance+side*lateral for distance in (150,210)
                 for lateral in (80,-80,0)]
        for q in sorted(choices,key=lambda q:np.linalg.norm(q-p)):
            if np.any(np.abs(q)>self.grid.size/2-35) or blocked[self.grid.index(q)]: continue
            if any(np.linalg.norm(q-v['p'])<60 for v in self.peers.values()): continue
            if self.grid.astar(p,q): return q
        return self.home.copy()

    def delivery_approach(self):
        """Route outside a sensed boundary; final contact uses live measurements."""
        if self.center is None:
            return None
        if self.dock_slot is not None:
            return self.dock_slot['approach'].copy()
        if len(self.disposal_boundary):
            blocked=self.grid.blocked(True)
            choices=[row[:2]+self.boundary_normal(row)*68 for row in self.disposal_boundary]
            choices=[q for q in choices if not blocked[self.grid.index(q)]]
            if choices:
                return min(choices,key=lambda q:np.linalg.norm(q-self.ekf.x[:2])).copy()
        outward = self.home-self.center if self.home is not None else self.ekf.x[:2]-self.center
        return self.center+outward/max(1.,np.linalg.norm(outward))*90.

    def event(self, name, **data):
        self.events.append(dict(t=self.t, drone=self.id, event=name, **data))

    def active_cargo_avoid(self):
        self.cargo_avoid=deque(((q,r,until) for q,r,until in self.cargo_avoid
                               if until>self.t),maxlen=6)
        return [(q,r) for q,r,_ in self.cargo_avoid]

    def cargo_plan(self, start, goal):
        avoid=self.active_cargo_avoid()
        if self.t<self.cargo_wide_until:
            path=self.grid.astar(start,goal,True,limit=9000,avoid=avoid,allow_narrow=False)
            if path:
                return path
            # A different safe narrow route is still usable. The failed section
            # remains excluded in both searches, including recursive fallbacks.
            return self.grid.astar(start,goal,True,limit=18000,narrow=True,avoid=avoid)
        return self.grid.astar(start,goal,True,avoid=avoid)

    def payload_segment_clear(self, start, goal, heading):
        """Validate a fixed-heading retreat using the estimated cargo capsule."""
        body=self.grid.blocked(False)
        if not self.grid.segment_clear(start,goal,body):
            return False
        # The grasp's sensed bearing locates the payload side. Check its radius
        # too; remembered empty-drone travel alone is not enough.
        payload=self.grid.inflated(16.)
        axis=np.array([math.cos(heading+self.payload_bearing),math.sin(heading+self.payload_bearing)])
        for offset in (28,):
            a,b=np.asarray(start)+offset*axis,np.asarray(goal)+offset*axis
            if np.any(np.abs(a)>self.grid.size/2-14) or np.any(np.abs(b)>self.grid.size/2-14):
                return False
            cells=self.grid.ray_cells(a,b)
            if payload[cells[0]] or not self.grid.segment_clear(a,b,payload):
                return False
        return True

    def cargo_stalled(self):
        if (len(self.cargo_progress)<self.cargo_progress.maxlen
                or self.stage not in ('TRANSPORT','NARROW_TRANSPORT','HOLDING','FIND_CENTER','RECOVER_PATH')
                or self.t-self.cargo_recovery_at<self.cargo_progress.maxlen
                or np.trace(self.ekf.P[:2,:2])>400):
            return False
        p=self.ekf.x[:2]
        goal=self.goal if self.goal is not None else self.cargo_failed_goal
        if self.stage=='HOLDING':
            if self.holding_goal is not None and np.linalg.norm(self.holding_goal-p)<35:
                return False  # Reached a valid waiting point; retain its queue role.
            if self.holding_goal is None and self.center is not None:
                goal=self.delivery_approach()
        # Use mission distance, not the distance to a nearby 12.5px A* node.
        return (goal is not None and np.linalg.norm(goal-p)>35 and
                np.max(np.linalg.norm(np.asarray(self.cargo_progress)-p,axis=1))<10)

    def begin_cargo_detour(self, waypoint):
        p=self.ekf.x[:2].copy()
        delta=np.asarray(waypoint)-p
        if np.linalg.norm(delta)<10:
            aim=self.cargo_failed_goal if self.cargo_failed_goal is not None else (
                self.delivery_approach() if self.center is not None else self.home)
            delta=aim-p if aim is not None else np.array([math.cos(self.ekf.x[2]),math.sin(self.ekf.x[2])])*50
        for q in self.path:
            if np.linalg.norm(q-p)>=40:
                delta=np.asarray(q)-p
                break
        failed=p+delta/max(1,np.linalg.norm(delta))*min(65,max(50,np.linalg.norm(delta)))
        lifetime=int(self.config.get('cargo_avoid_steps',360))
        self.cargo_avoid.append((failed,float(self.config.get('cargo_avoid_radius',32)),self.t+lifetime))
        self.cargo_wide_until=self.t+lifetime
        self.cargo_recovery_at=self.t
        self.cargo_progress.clear(); self.progress.clear()
        self.path=[]; self.last_plan=-1000; self.plan_retry_at=0
        if self.stage=='HOLDING' and self.holding_goal is not None:
            self.rejected[self.grid.index(self.holding_goal)]=self.t+180
        self.holding_goal=None; self.holding_plan_at=0
        self.dock_slot=None; self.dock_entered=False; self.dock_plan_at=0
        self.cargo_heading=float(self.ekf.x[2])
        self.cargo_exit=[]
        last=p.copy()
        for point in reversed(list(self.history)[:-1]):
            q=np.asarray(point)
            distance=np.linalg.norm(q-last)
            if distance<18:
                continue
            if distance>80 or not self.payload_segment_clear(last,q,self.cargo_heading):
                break
            self.cargo_exit.append(q.copy()); last=q
            if np.linalg.norm(q-p)>=90 or len(self.cargo_exit)>=6:
                break
        if not self.cargo_exit or np.linalg.norm(self.cargo_exit[-1]-p)<70:
            # If there is no valid travelled retreat, choose a sensed free
            # pullout. Keep the heading and validate the complete cargo path.
            blocked=self.grid.blocked(True)
            choices=[]
            for distance in (90,130,180):
                for angle in np.arange(8)*math.pi/4+self.cargo_heading:
                    q=p+distance*np.array([math.cos(angle),math.sin(angle)])
                    c=self.grid.index(q)
                    if (np.any(np.abs(q)>self.grid.size/2-45) or blocked[c]
                            or self.grid.seen[c]==0
                            or any(np.linalg.norm(q-msg['p'])<90 for msg in self.peers.values())):
                        continue
                    choices.append(q)
            footprint=self.grid.cargo_mask(self.cargo_heading,self.payload_bearing)
            for q in sorted(choices,key=lambda q:np.linalg.norm(q-failed),reverse=True)[:6]:
                path=self.grid.astar(p,q,True,limit=3000,allow_narrow=False,footprint=footprint)
                if path and all(self.payload_segment_clear(a,b,self.cargo_heading)
                                for a,b in zip([p]+path[:-1],path)):
                    self.cargo_exit=[q.copy() for q in path]
                    break
        self.cargo_exit_until=self.t+int(self.config.get('cargo_pullout_steps',120))
        self.event('CARGO_DETOUR',failed=failed.tolist(),retreat=bool(self.cargo_exit))
        if self.cargo_exit:
            self.stage='CARGO_BACKOUT'
            self.goal=self.cargo_exit[0].copy()
            command=self.track(self.goal,True,1)
            command['rotation']=0.
            return command
        self.wait_reason='携弹停滞，避开失败通道重新规划'
        return self.track(p,True,1)

    def observe(self, o):
        if self.t == o.t:
            return
        self.o, self.t = o, o.t
        self._wall_clock.observe(o.t, o.walltime)
        sec_per_step = self._wall_clock.sec_per_step()
        self.step_rate = (None if sec_per_step is None else 1.0 / sec_per_step)
        self.ekf.update(o)
        if self.ekf.initialized and getattr(o, "placed_bombs", ()) and finite(o.lidar):
            o.red_bomb_beams |= self.grid.placed_bomb_beams(o, self.ekf.x)
        localizer = getattr(self, "_lidar_localizer", None)
        if localizer is not None:
            localizer.update(o, self.ekf)
        if not self.ekf.initialized:
            self.stage = 'RELOCALIZE'
            return
        p = self.ekf.x[:2]
        if self.home is None:
            self.home = p.copy()
        self.history.append(p.tolist())
        self.progress.append(p.copy())
        if o.loaded:
            self.cargo_progress.append(p.copy())
        else:
            self.cargo_progress.clear()
        self.peers = {k:v for k,v in self.peers.items() if o.t-v['t'] <= self.config.get('peer_ttl',15)}
        self.peer_ack = []
        for msg in o.messages:
            if not isinstance(msg, dict) or msg.get('schema') != 1 or msg.get('id') == self.id:
                continue
            if not isinstance(msg.get('t'), int) or not 0 <= o.t-msg['t'] <= 15 or not finite(msg.get('p'),2):
                continue
            self.peers[msg['id']] = msg
            self.peer_ack.append(msg['id'])
            self.grid.merge(msg.get('tiles',[]))
            for row in msg.get('disposal',[])[:12]:
                if finite(row,4):
                    self.remember_disposal(np.asarray(row[:2]),np.asarray(row[2:]))
            for record in msg.get('cargo',[])[:16]:
                if not isinstance(record,dict) or not finite(record.get('p'),2):
                    continue
                owner=record.get('owner'); version=record.get('version'); stamp=record.get('t')
                if not isinstance(owner,int) or not 0<=owner<self.team_size or owner==self.id:
                    continue
                if not isinstance(version,int) or not isinstance(stamp,int) or not 0<=version<=stamp<=o.t:
                    continue
                if record.get('status') not in ('carrying','delivered','released'):
                    continue
                previous=self.cargo_records.get(owner,{})
                if (version,stamp)>(previous.get('version',-1),previous.get('t',-1)):
                    self.cargo_records[owner]=dict(record)
                    if record['status']=='delivered':
                        self.completed.append(np.asarray(record['p']))
                        self.targets={k:v for k,v in self.targets.items() if np.linalg.norm(v.x[:2]-record['p'])>48}
            for q in msg.get('completed',[])[:32]:
                if finite(q,2) and not any(np.linalg.norm(np.asarray(q)-v)<35 for v in self.completed):
                    self.completed.append(np.asarray(q))
                    self.targets={k:v for k,v in self.targets.items() if np.linalg.norm(v.x[:2]-q)>35}
            if finite(msg.get('center'),2) and self.center is None:
                self.center = np.asarray(msg['center'],float)
            for item in msg.get('targets',[])[:12]:
                if len(item) == 3 and finite(item):
                    self.associate(np.array(item[:2]), int(item[2]), remote=True)
        # Live lidar still reaches the collision shield EVERY step. Only the
        # persistent occupancy map is staggered to reduce repeated ray tracing.
        interval=max(1,int(self.config.get('mapping_interval',2)))
        if self.t-self.map_updated>=interval:
            self.grid.update(o, self.ekf.x)
            self.map_updated=self.t
        clusters = []
        center_points = []
        for d in o.detections or []:
            if not finite([d.distance,d.angle]) or d.distance <= 0:
                continue
            q = p + d.distance*np.array([math.cos(self.ekf.x[2]+d.angle), math.sin(self.ekf.x[2]+d.angle)])
            if d.kind == 'BOMB' and not d.grasped:
                if not any(np.linalg.norm(q-v)<22 for v in clusters):
                    clusters.append(q)
            if d.kind == 'DISPOSAL_CENTER':
                # Sensor measures a boundary, not the hidden center of the rectangle.
                direction=np.array([math.cos(self.ekf.x[2]+d.angle), math.sin(self.ekf.x[2]+d.angle)])
                self.remember_disposal(q,-direction)
                q += 25*direction
                center_points.append(q)
        if center_points and self.center is None:
            self.center = np.mean(center_points,axis=0)
        for q in clusters:
            self.associate(q,o.t)
            self.grid.bomb_probability[self.grid.index(q)] = .95
        # A remembered surface point is not evidence that a bomb is still there.
        # Remove a stale track only after several unobstructed, current scans.
        self.absent = deque(((q,t) for q,t in self.absent if o.t-t<90),maxlen=32)
        for key,target in list(self.targets.items()):
            delta=target.x[:2]-p
            distance=np.linalg.norm(delta)
            matched=any(np.linalg.norm(q-target.x[:2])<40 for q in clusters)
            visible=False
            if 15<distance<100 and finite(o.lidar) and finite(o.angles) and o.detections is not None:
                bearing=wrap(math.atan2(delta[1],delta[0])-self.ekf.x[2])
                indices=np.flatnonzero(np.abs([wrap(a-bearing) for a in o.angles])<.12)
                visible=len(indices)>0 and min(np.asarray(o.lidar)[indices])>distance+18
            if key!=self.target or not o.loaded:
                if visible and not matched:
                    since=self.missing_since.setdefault(key,o.t)
                    if o.t-since>=8:
                        self.absent.append((target.x[:2].copy(),o.t))
                        self.targets.pop(key)
                        self.missing_since.pop(key,None)
                        self.event('TARGET_CLEARED',position=target.x[:2].tolist())
                        if self.target==key:
                            self.target=None
                            self.goal,self.path=None,[]
                else:
                    self.missing_since.pop(key,None)
        # A stale observation is uncertain, not proof that a static bomb vanished.
        # Retain discovered targets until delivery or repeated visible-negative
        # evidence. Do not let a long detour silently erase a pocket's only track.
        if len(self.targets)>64:
            oldest=sorted((v.t,k) for k,v in self.targets.items() if k!=self.target)
            for _,key in oldest[:len(self.targets)-64]:
                self.targets.pop(key,None)
        if o.loaded and not self.loaded_before:
            self.cargo_avoid.clear(); self.cargo_progress.clear(); self.cargo_wide_until=0
            self.stage = 'SETTLE'
            self.settle_until = o.t+3
            self.event('GRASP_CONFIRMED')
            self.goal, self.path = None, []
            self.plan_retry_at = 0
            self.dock_slot=None
            self.dock_entered=False
            self.dock_plan_at=0
            self.dock_seen=-1000
            self.dock_contact_steps=0
            self.sweep_until=0
            self.holding_goal=None
            self.failed_docks=[]
            if hasattr(self,'arrival'): del self.arrival
            # Retain the actually travelled sensor-estimated approach, rather
            # than inventing a straight exit through a pocket's surrounding walls.
            self.cargo_heading=float(self.ekf.x[2])
            self.payload_bearing=self.grasp_bearing
            self.cargo_exit=[]
            last=p.copy()
            # Open-space pickups need no mandatory retreat. Near walls preserve
            # the recent approach while the now larger footprint exits the pocket.
            wall_near=any(distance<70 and not any(d.kind=='BOMB' and abs(wrap(angle-d.angle))<.2 and
                          abs(distance-d.distance)<22 for d in (o.detections or []))
                          for distance,angle in zip(o.lidar if finite(o.lidar) else [],o.angles if finite(o.angles) else []))
            if wall_near:
                for point in reversed(list(self.history)[:-1]):
                    q=np.asarray(point)
                    if np.linalg.norm(q-last)>=24:
                        self.cargo_exit.append(q.copy()); last=q
                    if np.linalg.norm(q-p)>=85:
                        break
            self.cargo_exit_until=o.t+120
            q=self.grasp_point if self.grasp_point is not None else (
                self.targets[self.target].x[:2] if self.target in self.targets else p)
            self.cargo_records[self.id]=dict(owner=self.id,version=o.t,t=o.t,status='carrying',p=q.tolist())
        if o.loaded and self.id in self.cargo_records:
            self.cargo_records[self.id]['t']=o.t
        if not o.loaded and self.loaded_before:
            self.cargo_avoid.clear(); self.cargo_progress.clear(); self.cargo_wide_until=0
            self.cargo_failed_goal=None
            self.cargo_exit=[]
            if self.id in self.cargo_records:
                record=self.cargo_records[self.id]
                record.update(version=o.t,t=o.t,status='delivered' if o.reward>0 else 'released')
                if o.reward>0:
                    self.completed.append(np.asarray(record['p']))
            if o.reward > 0:
                self.event('DISPOSED')
                if self.target in self.targets:
                    self.completed.append(self.targets[self.target].x[:2].copy())
                    self.targets.pop(self.target)
                self.stage = 'CLEAR_EXIT'
                if self.dock_slot is not None:
                    self.clear_exit_surface=self.dock_slot['surface'].copy()
                    self.goal=self.exit_goal(self.clear_exit_surface,self.dock_slot['normal'])
                else:
                    self.clear_exit_surface=p.copy()
                    self.goal=self.home.copy()
                self.clear_exit_until=o.t+180
                self.settle_until = o.t+15
            else:
                self.event('LOAD_LOST')
                self.stage = 'INSPECT'
                self.dock_slot=None
                self.dock_entered=False
                # Uncertain sector; no claim of a known drop location.
                self.goal = p + self.ekf.velocity*3
                self.settle_until = o.t+20
            self.target = None
            self.last_decision = o.t-1000
            self.path = []
        self.loaded_before = o.loaded
        self.features = self.make_features()

    def associate(self, q, t, remote=False):
        if remote and any(np.linalg.norm(q-v)<40 for v,_ in self.absent):
            return None
        if any(np.linalg.norm(q-v)<35 for v in self.completed):
            return None
        if self.targets:
            key, best = min(self.targets.items(), key=lambda kv:np.linalg.norm(kv[1].x[:2]-q))
            if np.linalg.norm(best.x[:2]-q)<32:
                if t > best.t and not remote:
                    best.update(q,t)
                return key
        if t<0 or t>self.t:
            return None
        key = f'{self.id}:{self.target_counter}'
        self.target_counter += 1
        self.targets[key] = Target(key,q,t)
        if not remote:
            self.event('BOMB_OBSERVED', position=q.tolist())
        return key

    def claim_available(self, q):
        # Relay pickup facts beyond the carrier's immediate radio neighborhood.
        # Only the source renews their timestamp; forwarding cannot revive an
        # abandoned cargo lease after a carrier disappears or reports a drop.
        for record in self.cargo_records.values():
            if record['owner']!=self.id and record['status']=='carrying' and self.t-record['t']<=240 and np.linalg.norm(q-record['p'])<48:
                return False
        active=self.target in self.targets and np.linalg.norm(q-self.targets[self.target].x[:2])<38
        for msg in self.peers.values():
            claim = msg.get('claim')
            if not isinstance(claim,dict) or not finite(claim.get('p'),2) or claim.get('until',-1)<self.t:
                continue
            if np.linalg.norm(q-np.asarray(claim['p'])) > 38:
                continue
            if msg.get('loaded') or msg.get('stage') in ('ALIGN','GRASP','SETTLE'):
                return False
            if not active:
                return False
            since=claim.get('since',msg['t'])
            # Simultaneous contenders compare their frozen initial route bid.
            # Later newcomers respect the older commitment. Moving closer cannot
            # repeatedly flip a running task's winner.
            if abs(since-self.claim_since)<=10:
                if (float(claim.get('bid',claim.get('cost',1e9))),msg['id'])<(self.claim_bid,self.id):
                    return False
            elif (since,msg['id'])<(self.claim_since,self.id):
                return False
        return True

    def service_candidates(self):
        if self.center is None:
            return []
        result = []
        return_goal=self.delivery_approach() if self.targets else None
        for key,target in self.targets.items():
            q = target.x[:2]
            if not self.claim_available(q) or self.rejected.get(('target',key),-1)>self.t:
                continue
            out = self.grid.astar(self.ekf.x[:2],q)
            back = self.grid.astar(q,return_goal,True)
            if out and back:
                cost = len(out)*self.grid.cell/7 + len(back)*self.grid.cell/4 + 25
                if cost+50 < self.remaining_steps():
                    result.append((cost,key))
        return sorted(result)

    def make_features(self):
        o, p = self.o, self.ekf.x[:2]
        ranges = np.full(8, 1.)
        if finite(o.lidar):
            pieces = np.array_split(np.nan_to_num(o.lidar,nan=0),8)
            ranges = np.array([min(v)/MAX_RANGE_LIDAR_SENSOR for v in pieces])
        f = [*(p/self.grid.size), math.sin(self.ekf.x[2]), math.cos(self.ekf.x[2]),
             *(self.ekf.velocity/10), o.health/25, float(o.loaded),
             self.t/self.config.get('max_steps',2000), min(1,np.trace(self.ekf.P[:2,:2])/200),
             float(self.center is not None), min(1,len(self.targets)/8), min(1,len(self.peers)/self.team_size),
             float(finite(o.lidar)),float(finite(o.gps)),float(o.comm_ok),
             float(np.mean(self.grid.coverage)),float(np.mean(self.grid.seen>0)),
             *(np.zeros(2) if self.center is None else (self.center-p)/self.grid.size),
             *ranges, *[float(self.option==v) for v in OPTIONS[:4]]]
        return np.asarray(f,np.float32)

    def choose(self):
        candidates = self.service_candidates()
        frontier = self.grid.candidates(
            self.ekf.x[:2], self.id, self.team_size, self.peers, self.t,
            self.rejected, candidate_region=getattr(self.grid, "candidate_region", None),
        )
        mask = [bool(frontier), bool(frontier), bool(candidates), self.home is not None, True]
        expert = 2 if candidates else (0 if frontier else 3)
        if self.t > self.config.get('max_steps',2000)-130 or self.o.health < 12:
            expert = 3
        action = expert
        metadata = None
        if self.policy is not None:
            action, metadata = self.policy.select(self.features,mask)
        self.last_mask = mask
        if self.decision_hook:
            self.decision_hook(self,self.features.copy(),mask[:],action,expert,metadata)
        self.option = OPTIONS[action]
        self.target = None
        search_path = []
        if action == 2:
            self.claim_since=self.t
            self.claim_bid=candidates[0][0]
            self.grasp_point=None
            self.target = candidates[0][1]
            target = self.targets[self.target]
            self.goal = target.x[:2].copy()
            self.stage = 'APPROACH'
        elif action in (0,1):
            self.stage = 'EXPLORE' if action==0 else 'INSPECT'
            self.goal = frontier[0]
            if self.search_selector is not None:
                selected = self.search_selector(frontier, self.grid.candidate_scores)
                if selected is not None:
                    self.goal, search_path = selected
        elif action == 3:
            self.stage = 'RETURN'
            self.goal = self.home.copy()
        else:
            self.stage = 'RELOCALIZE'
            self.goal = None
        self.path = search_path
        if search_path:
            self.last_plan = self.t
        self.last_decision = self.t
        self.event('OPTION', option=self.option, target=self.target)

    def clearance(self):
        # Only overlapping boundary patches compete. A distant carrier or one
        # using a different edge must not lock the whole disposal rectangle.
        if self.dock_slot is None:
            return True
        return self.dock_available(self.dock_slot['surface'])

    def decide(self):
        if not self.ekf.initialized or self.o.health <= 0:
            return dict(forward=0.,lateral=0.,rotation=0.,grasper=int(self.o.loaded))
        p = self.ekf.x[:2]
        loaded = self.o.loaded
        grip = int(loaded)
        self.wait_reason = ''
        if not loaded and self.stage=='SCAN':
            if self.t<self.scan_until:
                self.wait_reason='转向复查传感器视野'
                command=self.track(self.scan_point,False,0)
                command['rotation']=.5
                return command
            self.goal,self.path=None,[]
            self.stage='EXPLORE'
        if loaded:
            if self.t < self.settle_until:
                self.wait_reason = '载荷稳定'
                return self.track(p,True,1)
            while self.cargo_exit and np.linalg.norm(self.cargo_exit[0]-p)<22:
                if len(self.cargo_exit)>1 and not self.payload_segment_clear(p,self.cargo_exit[1],self.cargo_heading):
                    break
                self.cargo_exit.pop(0)
            if self.cargo_exit and self.t<self.cargo_exit_until:
                self.stage='CARGO_BACKOUT'
                self.wait_reason='保持夹爪，沿已走通的来路退出抓取区'
                self.goal=self.cargo_exit[0].copy()
                command=self.track(self.goal,True,1)
                command['rotation']=float(np.clip(wrap(self.cargo_heading-self.ekf.x[2]),-.2,.2))
                return command
            if self.cargo_exit:
                self.event('BACKOUT_TIMEOUT')
                self.cargo_exit=[]
                self.progress.clear()
            if self.stage=='RECOVER_PATH' and self.cargo_stalled():
                return self.begin_cargo_detour(self.cargo_failed_goal)
            if self.t < self.plan_retry_at:
                self.stage = 'RECOVER_PATH'
                self.wait_reason = '返程路径受阻，扫描后重试'
                command = self.track(p,True,1)
                command['rotation'] = .18
                return command
            was_docking=self.stage in ('DOCK','DELIVERY_SWEEP')
            self.stage = 'TRANSPORT'
            if self.center is None:
                self.stage = 'FIND_CENTER'
                if self.goal is None or np.linalg.norm(self.goal-p)<35 or self.t-self.last_decision>65:
                    choices = self.grid.candidates(
                        p, self.id, self.team_size, self.peers, self.t, self.rejected,
                        candidate_region=getattr(self.grid, "candidate_region", None),
                    )
                    self.goal = choices[0] if choices else self.home.copy()
                    self.path = []
                    self.last_decision = self.t
            else:
                if not hasattr(self,'arrival') and np.linalg.norm(p-self.delivery_approach())<250:
                    self.arrival = self.t
                reserved=self.select_dock() if len(self.disposal_boundary) else True
                self.goal = self.delivery_approach()
                if not reserved or not self.clearance():
                    self.stage = 'HOLDING'
                    self.dock_entered=False
                    self.wait_reason = '回收边缘排队，移至外围等待点'
                    self.goal = self.holding_position()
                if self.stage=='TRANSPORT':
                    center_hits=[d for d in (self.o.detections or []) if d.kind=='DISPOSAL_CENTER']
                    if self.dock_slot is not None:
                        center_hits=[d for d in center_hits if np.linalg.norm(
                            p+d.distance*np.array([math.cos(self.ekf.x[2]+d.angle),math.sin(self.ekf.x[2]+d.angle)])-
                            self.dock_slot['surface'])<75]
                    command=self.dock_command(center_hits,was_docking)
                    if command is not None:
                        return command
        else:
            clearing=(self.stage=='CLEAR_EXIT' and self.clear_exit_surface is not None and
                      np.linalg.norm(p-self.clear_exit_surface)<120 and self.t<self.clear_exit_until)
            if not clearing and self.stage=='CLEAR_EXIT':
                self.dock_slot=None; self.dock_entered=False; self.holding_goal=None
                self.stage='EXPLORE'; self.goal=None; self.path=[]
            if not clearing and hasattr(self,'arrival'):
                del self.arrival
            if clearing:
                self.wait_reason='交付后离开回收边缘'
            elif self.stage=='INSPECT' and self.t < self.settle_until:
                pass
            elif self.target is not None and self.target in self.targets:
                target = self.targets[self.target]
                if not self.claim_available(target.x[:2]) and self.stage not in ('ALIGN','GRASP'):
                    self.event('CLAIM_YIELDED')
                    self.rejected[('target',self.target)] = self.t+60
                    self.target = None
                    self.choose()
                elif self.t-self.last_decision > self.config.get('grasp_timeout',100)+150:
                    self.event('SERVICE_TIMEOUT')
                    self.rejected[('target',self.target)] = self.t+100
                    self.target = None
                    self.choose()
                else:
                    distance = np.linalg.norm(target.x[:2]-p)
                    lead = min(12,distance/5)
                    self.goal = target.x[:2]+target.x[2:]*lead
                    if distance < 50:
                        self.stage = 'GRASP'
                        grip = 1
                        hit=self.target_detection()
                        if hit is not None:
                            self.grasp_bearing=hit.angle
                            # Keep closing gently on current relative measurements.
                            # A noisy world-coordinate surface estimate can otherwise
                            # bring the PD controller to rest before physical contact.
                            direction=np.array([math.cos(self.ekf.x[2]+hit.angle),math.sin(self.ekf.x[2]+hit.angle)])
                            self.goal=p+(hit.distance+8)*direction
                            self.grasp_point=p+hit.distance*direction
            elif self.goal is not None and np.linalg.norm(self.goal-p)<35 and self.option in ('EXPLORE','INSPECT'):
                return self.begin_scan()
            elif self.goal is None and self.t < self.plan_retry_at:
                self.wait_reason = '探索路径不可达，等待下次规划'
                return dict(forward=0., lateral=0., rotation=.18, grasper=0)
            elif (self.goal is None or np.linalg.norm(self.goal-p)<35 or
                  self.t-self.last_decision >= max(150,self.config.get('decision_interval',65)) or
                  (self.targets and self.center is not None and self.option != 'SERVICE_BOMB' and
                   self.t-self.last_decision>35 and self.t%20==self.id%20 and self.service_candidates())):
                self.choose()
        if self.goal is None:
            return dict(forward=0.,lateral=0.,rotation=.18,grasper=grip)
        if self.stage in ('GRASP','DOCK'):
            waypoint = self.goal
        else:
            if not self.path or self.t-self.last_plan >= self.config.get('replan_interval',18):
                self.path = self.cargo_plan(p,self.goal) if loaded else self.grid.astar(p,self.goal)
                self.narrow_route=loaded and self.grid.last_narrow
                self.last_plan = self.t
                if not self.path:
                    if loaded:
                        self.cargo_failed_goal=self.goal.copy()
                    failed_goal = self.goal.tolist()
                    self.rejected[self.grid.index(self.goal)] = self.t+90
                    self.goal = None
                    self.event('NO_PATH',goal=failed_goal,loaded=loaded)
                    if not loaded:
                        self.plan_retry_at = self.t + self.config.get('replan_interval', 18)
                    if loaded:
                        if self.dock_slot is not None:
                            self.failed_docks.append((self.dock_slot['surface'].copy(),self.t+120))
                            self.dock_slot=None; self.dock_entered=False; self.dock_plan_at=0
                        self.plan_retry_at = self.t+self.config.get('replan_interval',18)
                        self.stage = 'RECOVER_PATH'
                        self.wait_reason = '返程路径受阻，扫描后重试'
                        if self.cargo_stalled():
                            return self.begin_cargo_detour(self.cargo_failed_goal)
                    return self.track(p,loaded,grip)
            # Do not skip a bend by aiming two cells ahead of it.
            while len(self.path)>1 and np.linalg.norm(self.path[0]-p)<15:
                self.path.pop(0)
            waypoint = self.path[0]
            # Look ahead along a collision-checked segment, rather than braking
            # at every 12.5px cell. Never skip a turn through an inflated wall.
            mask=self.grid.blocked(loaded and not self.narrow_route)
            if loaded:
                mask |= self.grid.avoid_mask(p,self.active_cargo_avoid())
            cruise=self.config.get('loaded_speed',7.) if loaded else self.config.get('empty_speed',9.)
            lookahead=max(45.,min(85.,cruise*8.))
            if loaded and self.narrow_route:
                lookahead=45.
            for candidate in self.path[1:10]:
                if np.linalg.norm(candidate-p)>lookahead:
                    break
                if not self.grid.segment_clear(p,candidate,mask):
                    break
                waypoint=candidate
            if loaded and self.narrow_route and self.stage=='TRANSPORT':
                self.stage='NARROW_TRANSPORT'
            if not loaded and self.target is None and len(self.path)==1 and np.linalg.norm(waypoint-p)<15 and self.option in ('EXPLORE','INSPECT'):
                if np.linalg.norm(self.goal-p)>45:
                    self.rejected[self.grid.index(self.goal)]=self.t+150
                return self.begin_scan()
        if loaded and self.cargo_stalled():
            return self.begin_cargo_detour(waypoint)
        if not loaded and len(self.progress)==35 and np.linalg.norm(p-self.progress[0])<8 and np.linalg.norm(waypoint-p)>40:
            self.event('STALLED')
            self.rejected[self.grid.index(self.goal)] = self.t+100
            self.path = []
            self.progress.clear()
            if not loaded and self.target is None and self.stage!='CLEAR_EXIT':
                self.goal = None
                self.progress.clear()
            # Stable ID selects a side, but shield still validates each movement.
            waypoint = p + 40*np.array([math.cos(self.ekf.x[2]+(1 if self.id%2 else -1)*1.4),
                                       math.sin(self.ekf.x[2]+(1 if self.id%2 else -1)*1.4)])
        return self.track(waypoint,loaded,grip)

    def begin_scan(self):
        self.stage='SCAN'
        self.scan_until=self.t+12
        self.scan_point=self.ekf.x[:2].copy()
        self.event('SCAN')
        command=self.track(self.scan_point,False,0)
        command['rotation']=.5
        return command

    def target_detection(self):
        if self.target not in self.targets:
            return None
        q=self.targets[self.target].x[:2]
        hits=[]
        for d in self.o.detections or []:
            if d.kind!='BOMB' or d.grasped or not finite([d.distance,d.angle]):
                continue
            p=self.ekf.x[:2]+d.distance*np.array([math.cos(self.ekf.x[2]+d.angle),math.sin(self.ekf.x[2]+d.angle)])
            if np.linalg.norm(p-q)<40:
                hits.append(d)
        return min(hits,key=lambda d:d.distance) if hits else None

    def passing_waypoint(self, waypoint):
        """Stable keep-right encounter target; no A* rebuild or peer occupancy map.

        One-car-width lateral offset is used when local lidar confirms room.
        Otherwise the higher-ID drone backs out, leaving a single lane clear.
        The detour survives the original global waypoint changing every step.
        """
        p = self.ekf.x[:2]
        target = np.asarray(waypoint, dtype=float)
        if not finite(self.o.lidar) or not finite(self.o.angles):
            self._passing = None
            return target
        state = self._passing
        if state is not None:
            peer = self.peers.get(state["peer"])
            if (peer is None or np.linalg.norm(np.asarray(peer["p"]) - p) > 130
                    or self.goal is None
                    or np.linalg.norm(np.asarray(self.goal) - state["goal"]) > 35
                    or float((np.asarray(peer["p"]) - p) @ state["forward"]) < -22):
                state = self._passing = None
        if state is None and self.goal is not None:
            direction = np.asarray(self.goal, dtype=float) - p
            length = np.linalg.norm(direction)
            if length > 12:
                forward = direction / length
                for key, msg in sorted(self.peers.items()):
                    if not finite(msg.get("goal"), 2):
                        continue
                    peer_p = np.asarray(msg["p"], dtype=float)
                    separation = peer_p - p
                    separation_len = np.linalg.norm(separation)
                    peer_dir = np.asarray(msg["goal"], dtype=float) - peer_p
                    peer_length = np.linalg.norm(peer_dir)
                    if (not 28 < separation_len < 105 or peer_length < 12
                            or float(separation @ forward) < .3 * separation_len
                            or abs(float(separation @ np.array([forward[1], -forward[0]]))) > 42
                            or float(peer_dir @ forward) > -.4 * peer_length):
                        continue
                    right = np.array([forward[1], -forward[0]])
                    bearings = (np.asarray(self.o.angles) + self.ekf.x[2]
                                - math.atan2(right[1], right[0]) + math.pi) % (2*math.pi) - math.pi
                    available = np.asarray(self.o.lidar)[np.abs(bearings) < .28]
                    right_clear = float(np.min(available)) if len(available) else 0.
                    mode = "right" if right_clear > 41 else ("backoff" if self.id > key else "through")
                    state = self._passing = dict(peer=key, mode=mode,
                        forward=forward, right=right, start=p.copy(),
                        offset=min(28., max(0., right_clear - 28.)),
                        goal=np.asarray(self.goal, dtype=float).copy())
                    break
        if state is None or state["mode"] == "through":
            return target
        if state["mode"] == "backoff":
            # Recede until there is a passing pocket. Never try to squeeze two
            # drone footprints side-by-side through a single-drone aisle.
            if float((p - state["start"]) @ state["forward"]) < -45:
                state["start"] = p.copy()
            return state["start"] - 60 * state["forward"]
        lateral = float((p - state["start"]) @ state["right"])
        if lateral < state["offset"] - 3:
            return (state["start"] + state["offset"] * state["right"]
                    + 25 * state["forward"])
        return p + 50 * state["forward"] + 5 * state["right"]

    def track(self, waypoint, loaded, grip):
        if not loaded and self.stage in ("RED_PLACE", "CROSSING", "EXPLORE", "INSPECT"):
            waypoint = self.passing_waypoint(waypoint)
        else:
            self._passing = None
        delta = np.asarray(waypoint)-self.ekf.x[:2]
        distance = np.linalg.norm(delta)
        speed = self.config.get('loaded_speed',7.) if loaded else self.config.get('empty_speed',9.)
        speed = min(speed, .22*distance)
        if self.stage == 'GRASP':
            speed = min(speed,2.5)
        if loaded and self.stage=='DOCK':
            speed=min(speed,2.5)
        if loaded and self.stage=='NARROW_TRANSPORT':
            speed=min(speed,2.5)
            yaw_error=abs(wrap(math.atan2(delta[1],delta[0])-self.ekf.x[2])) if distance>1 else 0.
            yaw_error=min(yaw_error,abs(math.pi-yaw_error))
            if yaw_error>.65:
                speed*=.45
        if loaded and self.stage=='CARGO_BACKOUT':
            speed=min(speed,2.2)
        # Absolute world-frame covariance is not a measure of immediate
        # collision risk. The live Lidar shield below already controls that.
        # Do not impose the old 2 px/step GPS-outage speed ceiling.
        desired = delta/max(distance,1)*speed
        self._corridor_model = None
        # For red, local physical clearance must not depend on EKF lateral
        # position accuracy in No-GPS regions. Use live body-frame beams to
        # steer along the actual passage rather than a guessed map centre.
        if (not loaded and getattr(self, '_lidar_localizer', None) is not None
                and finite(self.o.lidar) and finite(self.o.angles)):
            yaw = self.ekf.x[2]
            c, s = math.cos(yaw), math.sin(yaw)
            goal_body = np.array([c*delta[0]+s*delta[1],
                                  -s*delta[0]+c*delta[1]])
            self._corridor_model = corridor_from_lidar(
                self.o.lidar, self.o.angles, goal_body,
                getattr(self.o,'detections',()), allow_single=True)
            previous = getattr(self, '_local_wall_heading', None)
            last = getattr(self, '_local_wall_step', -1000)
            if previous is not None and getattr(self,'t',0)-last <= 10:
                # In the last 70px before a waypoint, the bearing derived
                # from a drifting global pose can rotate toward a side wall.
                # Prefer a *freshly reobserved* physical wall axis then.
                if self._corridor_model is None or (
                        self.o.gps is None and distance < 70.):
                    measured = corridor_from_lidar(
                        self.o.lidar, self.o.angles, previous,
                        getattr(self.o,'detections',()), allow_single=True)
                    if measured is not None:
                        self._corridor_model = measured
            if self._corridor_model is not None:
                # The local heading is a *measurement*, never a command to
                # remain indefinitely in a corridor. Single-wall geometry
                # still allows turning out once the physical wall ends.
                if self._corridor_model.get('paired', True):
                    self._local_wall_heading = self._corridor_model['tangent'].copy()
                    self._local_wall_step = getattr(self, 't', 0)
                body_velocity = local_desired_velocity(
                    goal_body, speed, self._corridor_model,
                    getattr(self.o, 'odom', None))
                desired = np.array([c*body_velocity[0]-s*body_velocity[1],
                                    s*body_velocity[0]+c*body_velocity[1]])
        force = (desired-self.ekf.velocity)*(.28 if loaded else .18)
        force = self.shield(force,loaded)
        angle = self.ekf.x[2]
        c,s = math.cos(angle),math.sin(angle)
        body = np.array([c*force[0]+s*force[1],-s*force[0]+c*force[1]])
        body /= max(1,np.linalg.norm(body))
        target_yaw = math.atan2(delta[1],delta[0]) if distance>10 else angle
        if loaded and self.stage=='DOCK':
            target_yaw=wrap(target_yaw-self.payload_bearing)
        if loaded and self.stage=='NARROW_TRANSPORT' and abs(wrap(target_yaw-angle))>math.pi/2:
            target_yaw=wrap(target_yaw+math.pi)
        rotation = np.clip(wrap(target_yaw-angle)*1.1,-.65,.65)
        if loaded:
            rotation = np.clip(rotation,-.25,.25)
        # Red drones can translate laterally; in an outage, turning the body
        # toward every waypoint adds heading integration noise but no ability
        # to navigate that wasn't already provided by forward/lateral thrust.
        if (getattr(self, "_lidar_localizer", None) is not None
                and self.o.gps is None and self.o.compass is None):
            rotation = 0.
        return dict(forward=float(body[0]),lateral=float(body[1]),rotation=float(rotation),grasper=int(grip))

    def shield(self, force, loaded):
        if not finite(self.o.lidar):
            self.shield_count += 1
            return np.clip(-self.ekf.velocity*.25,-1,1)
        v = self.ekf.velocity
        radius = 42 if loaded else 26
        result = np.asarray(force).copy()
        distances=np.asarray(self.o.lidar)
        angles=np.asarray(self.o.angles)
        contact_kind = 'BOMB' if self.stage=='GRASP' else ('DISPOSAL_CENTER' if loaded and self.stage in ('DOCK','TRANSPORT','DELIVERY_SWEEP') else None)
        contacts=self.contact_beams(distances,angles,(contact_kind,)) if contact_kind else np.zeros(len(distances),bool)
        if contact_kind=='BOMB':
            # Only the selected bomb may be contacted, not a nearby second one.
            selected=[]
            for d in self.o.detections or ():
                if d.kind=='BOMB' and not d.grasped and self.goal is not None:
                    q=self.ekf.x[:2]+d.distance*np.array([math.cos(self.ekf.x[2]+d.angle),math.sin(self.ekf.x[2]+d.angle)])
                    if np.linalg.norm(q-self.goal)<35:
                        selected.append(d)
            contacts=np.zeros(len(distances),bool)
            for d in selected:
                contacts|=(np.abs((angles-d.angle+math.pi)%(2*math.pi)-math.pi)<.18)&(np.abs(distances-d.distance)<18)
        beams=[]
        for distance,angle,contact in zip(distances,angles,contacts):
            if not math.isfinite(distance) or distance <= 0 or distance>110:
                continue
            # Task contact is allowed only for the currently sensed intended object.
            if contact:
                continue
            beams.append((distance,angle))
        # One representative per angular sector; repeated beams cannot accumulate
        # artificial force or make the control depend on lidar resolution.
        # A single 2.5px Gaussian under-return must not create a phantom
        # obstacle and trigger a full-force sideways shove in a tight aisle.
        # Use the 20th-percentile hit in each 22.5-degree sector instead of
        # the single shortest beam. Real walls span many neighbouring rays.
        sector_returns = {}
        for distance,angle in beams:
            sector = int((angle+math.pi)/(2*math.pi)*16)%16
            sector_returns.setdefault(sector,[]).append((distance,angle))
        sectors = {k:sorted(values)[len(values)//5]
                   for k,values in sector_returns.items()}
        # CPA prevents ordinary encounters. Head-on peers use a persistent
        # keep-right waypoint (or backoff when the side wall is too close).
        for key,msg in self.peers.items():
            q = np.asarray(msg['p'])-self.ekf.x[:2]
            distance = np.linalg.norm(q)
            rel = np.asarray(msg.get('v',[0,0]))-v
            tau = np.clip(-float(q@rel)/max(.1,float(rel@rel)),0,5)
            head_on = (distance < 100 and self.goal is not None
                       and finite(msg.get('goal'), 2)
                       and float((np.asarray(self.goal)-self.ekf.x[:2])@q) > 0
                       and float((np.asarray(msg['goal'])-msg['p'])@q) < 0)
            if head_on or (distance < 100 and np.linalg.norm(q+tau*rel)<radius+20):
                n = q/max(1,distance)
                if head_on:
                    passing = getattr(self, "_passing", None)
                    if passing is not None and passing["peer"] == key:
                        # The target waypoint already expresses the maneuver.
                        # Keep emergency separation without cancelling lateral motion.
                        if distance < 33:
                            result -= n * .5
                    else:
                        result -= n * (.55 if self.id > key else .08)
                        if self.id > key:
                            result += np.array([n[1], -n[0]]) * .55
                    continue
                own_priority = 0 if loaded else 1 if self.target is not None else 2
                peer_priority = (0 if msg.get('loaded') else 1 if
                    msg.get('stage') in ('APPROACH','ALIGN','GRASP') else 2)
                if own_priority < peer_priority:
                    weight=.15
                elif own_priority > peer_priority:
                    weight=.65
                else:
                    weight=.65 if self.id>key else .3
                result -= n*weight
        model = getattr(self, '_corridor_model', None) if not loaded else None
        # Red empty-carrier clearance: use the 10px hull + 2px side margin
        # only for mostly lateral LiDAR returns without a fitted corridor.
        intended = v + np.asarray(force) / .18
        intended_norm = float(np.linalg.norm(intended))
        red_side_clearance = (not loaded and model is None
                              and getattr(self, '_lidar_localizer', None) is not None
                              and intended_norm > .1)
        if model is not None:
            # Collision constraints for fitted walls act on the *normal*
            # motion, not on oblique beams that happen to hit a wall farther
            # ahead along a safe parallel route.
            yaw = self.ekf.x[2]
            c, s = math.cos(yaw), math.sin(yaw)
            n_body = model['normal']
            n_world = np.array([c*n_body[0]-s*n_body[1],
                                s*n_body[0]+c*n_body[1]])
            # Predict the next one-step normal displacement under the real
            # 300 N / 50 kg thrust scale. Do not add a second, uncalibrated
            # repulsion to the lateral PD controller: that produced a +/-1
            # force oscillation in 25px passages with noisy wall bearings.
            body_margin = 11.5
            acceleration = 6.0
            damping = .95
            for sign, wall_distance in ((1.,model['left']),(-1.,model['right'])):
                if not math.isfinite(wall_distance):
                    continue
                wall_normal = sign*n_world
                closing = float(v@wall_normal)
                allowed_outward_velocity = max(0.,wall_distance-body_margin)
                max_inward_force = (allowed_outward_velocity/damping-closing)/acceleration
                inward = float(result@wall_normal)
                if inward > max_inward_force:
                    result -= wall_normal*(inward-max_inward_force)
        for distance,angle in sectors.values():
            if is_side_wall_beam(model, distance, angle):
                continue
            n = np.array([math.cos(self.ekf.x[2]+angle),math.sin(self.ekf.x[2]+angle)])
            closing = max(0,float(v@n))
            # A circle around the full load seals a legal narrow aisle. In the
            # directional modes keep the body margin sideways and the longer
            # payload margin along its last sensed grasp bearing.
            beam_radius=radius
            if red_side_clearance and float(n @ intended) / intended_norm < .85:
                beam_radius = 12.  # radius 10px + 2px side margin
            if loaded and self.stage in ('NARROW_TRANSPORT','CARGO_BACKOUT'):
                beam_radius=max(26.,16+28*math.cos(angle-self.payload_bearing))
            required = beam_radius+closing*1.5+closing**2/5
            if distance < required:
                result -= n*min(.6,(required-distance)/max(beam_radius,1))*.06
                inward = float(result@n)
                if inward>0:
                    result -= n*inward
                if closing>.5:
                    result -= n*min(.65,closing*.16)
        norm = np.linalg.norm(result)
        result /= max(1,norm)
        if np.linalg.norm(result-force)>.15:
            self.shield_count += 1
        # Emergency braking is never delayed by a rate limiter.
        self.last_action = result
        return result

    def message(self):
        if not self.ekf.initialized or self.o is None:
            return None
        p = self.ekf.x[:2]
        claim = None
        if self.target in self.targets:
            q = self.targets[self.target].x[:2]
            claim = dict(p=q.tolist(),cost=float(np.linalg.norm(q-p)),until=self.t+self.config.get('lease_steps',90),
                         since=self.claim_since,bid=self.claim_bid if math.isfinite(self.claim_bid) else float(np.linalg.norm(q-p)))
        dock=None
        if self.dock_slot is not None and self.stage!='HOLDING' and (self.o.loaded or self.stage=='CLEAR_EXIT'):
            dock=dict(surface=self.dock_slot['surface'].tolist(),since=getattr(self,'arrival',self.t))
        boundary=[]
        if self.t%10==self.id%10 and len(self.disposal_boundary):
            indices=(np.arange(min(12,len(self.disposal_boundary)))+(self.t//10)*12)%len(self.disposal_boundary)
            boundary=self.disposal_boundary[indices].tolist()
        return dict(schema=1,id=self.id,t=self.t,p=p.tolist(),v=self.ekf.velocity.tolist(),
                    goal=None if self.goal is None else self.goal.tolist(),option=self.option,stage=self.stage,
                    loaded=self.o.loaded,center=None if self.center is None else self.center.tolist(),
                    claim=claim,arrival=getattr(self,'arrival',self.t),ack=self.peer_ack[:],
                    dock=dock,disposal=boundary,
                    holding=self.holding_goal.tolist() if self.stage=='HOLDING' and self.holding_goal is not None else None,
                    targets=[[float(v.x[0]),float(v.x[1]),v.t] for v in list(self.targets.values())[:12]],
                    completed=[q.tolist() for q in self.completed],
                    cargo=[dict(r) for r in self.cargo_records.values()],
                    tiles=self.grid.deltas(self.t))

