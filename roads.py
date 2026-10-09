"""
Road geometry from BeamNG's AI navigation graph (map.getMap()): nodes with position + half-width,
links with one-way / speed-limit info. Gives the car's lateral offset, heading error, a lookahead
target on the correct lane, the speed limit, and whether it is off-road or on the wrong side.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

NAVGRAPH_LUA = """
local m = map.getMap()
local out = {}
for id, n in pairs(m.nodes) do
  local L = {}
  for o, l in pairs(n.links) do
    L[o] = {l.oneWay and 1 or 0, l.speedLimit or 0, l.drivability or 1, l.inNode or ''}
  end
  out[id] = {n.pos.x, n.pos.y, n.pos.z, n.radius, L}
end
return jsonEncode(out)
"""


@dataclass
class RoadInfo:
    lateral: float          # signed offset from centerline, + = right of travel direction (m)
    half_width: float       # road half-width (m)
    heading_err: float      # angle from car heading to lookahead target, + = target on the LEFT (rad)
    road_align: float       # cos(angle between car heading and road direction)
    off_road: bool
    wrong_side: bool        # left half of a two-way road, or against a one-way
    speed_limit: float      # m/s
    dist_left_edge: float   # m from car to left road edge (negative = beyond it)
    dist_right_edge: float
    dist_left_lane: float   # m to the left boundary of OUR lane (centre line on two-way roads)
    dist_right_lane: float  # m to the right boundary of our lane (road edge)
    target: np.ndarray      # lookahead point (x, y)
    curve_speed: float      # comfortable speed for the bends ahead (m/s)
    near_err: float = 0.0   # bearing to the lane centre a few metres ahead (+ = left)
    tlc_left: float = 99.0  # time to cross the left lane line at the current heading/speed (s)
    tlc_right: float = 99.0 # time to cross the right lane line (road edge) (s)


class RoadNet:
    def __init__(self, bng):
        raw = json.loads(bng.control.queue_lua_command(NAVGRAPH_LUA, response=True))
        self.ids = list(raw.keys())
        self.idx = {k: i for i, k in enumerate(self.ids)}
        self.pos = np.array([[v[0], v[1]] for v in raw.values()])
        self.rad = np.array([max(v[3], 1.5) for v in raw.values()])
        self.z = np.array([v[2] for v in raw.values()])
        self.links: list[dict[int, tuple]] = [dict() for _ in self.ids]
        edges = []
        for k, v in raw.items():
            a = self.idx[k]
            for o, (one_way, lim, drv, in_node) in (v[4] or {}).items():
                if o not in self.idx:
                    continue
                b = self.idx[o]
                if drv is not None and drv <= 0.0:
                    continue  # skip non-drivable paths
                # allowed travel direction for one-way links: from inNode to the other node
                fwd = None
                if one_way:
                    fwd = (a, b) if in_node == k else (b, a)
                # navgraph lists each link under only one of its nodes: store both ways
                self.links[a][b] = (fwd, lim or 0.0)
                self.links[b][a] = (fwd, lim or 0.0)
                edges.append((min(a, b), max(a, b)))
        edges = sorted(set(edges))
        self.edges = np.array(edges)
        mid = (self.pos[self.edges[:, 0]] + self.pos[self.edges[:, 1]]) / 2
        self.tree = cKDTree(mid)
        print(f"[roads] navgraph: {len(self.ids)} nodes, {len(self.edges)} edges")

    # ------------------------------------------------------------------
    def _nearest_edge(self, p):
        cand = self.tree.query_ball_point(p, 80.0)
        if not cand:
            _, i = self.tree.query(p)
            cand = [i]
        e = self.edges[cand]
        A, B = self.pos[e[:, 0]], self.pos[e[:, 1]]
        AB = B - A
        L2 = (AB ** 2).sum(1) + 1e-9
        t = np.clip(((p - A) * AB).sum(1) / L2, 0, 1)
        proj = A + AB * t[:, None]
        d = np.linalg.norm(p - proj, axis=1)
        # subtract road width so wide roads win when we are on them
        r = self.rad[e[:, 0]] * (1 - t) + self.rad[e[:, 1]] * t
        j = int(np.argmin(d - r))
        return int(e[j, 0]), int(e[j, 1]), float(t[j]), proj[j], float(r[j])

    def road_pose(self, pos, heading):
        """Nearest spot on a road, in the right-hand lane, facing along the road
        (the direction closest to the car's current heading). Returns (xyz, quat)."""
        p = np.asarray(pos[:2], dtype=float)
        h = np.asarray(heading[:2], dtype=float); h /= (np.linalg.norm(h) + 1e-9)
        a, b, t, proj, half_w = self._nearest_edge(p)
        seg = self.pos[b] - self.pos[a]; seg /= (np.linalg.norm(seg) + 1e-9)
        fwd, _ = self.links[a].get(b, (None, 0.0))
        if fwd is not None:                      # one-way: must face the legal direction
            if fwd != (a, b):
                seg = -seg
            lane = 0.0
        else:
            if seg @ h < 0:
                seg = -seg
            lane = 0.5 * half_w
        right = np.array([seg[1], -seg[0]])
        xy = proj + right * lane
        z = self.z[a] * (1 - t) + self.z[b] * t + 0.5
        yaw = math.atan2(-seg[0], -seg[1])       # BeamNG: identity rotation faces -y
        quat = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        return (float(xy[0]), float(xy[1]), float(z)), quat

    def _next_node(self, prev, cur, heading):
        """Straightest continuation at a junction (respecting one-way rules)."""
        best, best_dot = None, -2.0
        for nb, (fwd, _) in self.links[cur].items():
            if nb == prev:
                continue
            if fwd is not None and fwd != (cur, nb):
                continue
            d = self.pos[nb] - self.pos[cur]
            n = np.linalg.norm(d)
            if n < 1e-3:
                continue
            dot = float(d @ heading) / n
            if dot > best_dot:
                best, best_dot = nb, dot
        return best

    def query(self, pos, heading, speed, look_k=1.4) -> RoadInfo:
        p = np.asarray(pos[:2], dtype=float)
        h = np.asarray(heading[:2], dtype=float)
        h = h / (np.linalg.norm(h) + 1e-9)
        a, b, t, proj, half_w = self._nearest_edge(p)
        seg = self.pos[b] - self.pos[a]
        seg = seg / (np.linalg.norm(seg) + 1e-9)
        if seg @ h < 0:                       # travel direction follows the car
            a, b, seg, t = b, a, -seg, 1 - t
        fwd, lim = self.links[a].get(b, (None, 0.0))
        one_way = fwd is not None
        against_one_way = one_way and fwd != (a, b)

        right = np.array([seg[1], -seg[0]])   # right-hand normal (z-up, x/y map plane)
        lateral = float((p - proj) @ right)

        # also scan further ahead for bends to set a safe speed
        curve_speed = self._curve_speed(a, b, seg, proj, max(60.0, 3.0 * speed))
        lane_off = 0.0 if one_way else 0.5 * half_w     # keep right on two-way roads

        def lane_point(dist):
            c, d = self._point_ahead(a, b, proj, seg, dist)
            return c + np.array([d[1], -d[0]]) * lane_off

        def bearing(pt):
            to_t = pt - p
            return math.atan2(h[0] * to_t[1] - h[1] * to_t[0], h @ to_t)   # + = point on the left

        # time to lane crossing: how soon each lane line is reached if the car keeps its heading
        lat_vel = speed * float(h @ right)                 # + = drifting right
        d_left = (half_w + lateral) if one_way else (lateral + 0.3)
        d_left -= 0.95                                     # car half width: body touches the line
        d_right = (half_w - lateral) - 0.95
        tlc_l = max(0.0, d_left) / -lat_vel if lat_vel < -0.05 else 99.0
        tlc_r = max(0.0, d_right) / lat_vel if lat_vel > 0.05 else 99.0

        # two-point steering (Salvucci & Gray): far point anticipates bends, near point keeps
        # the car centred in its lane (cancels corner cutting)
        target = lane_point(max(10.0, look_k * speed))
        ang = bearing(target)
        near_ang = bearing(lane_point(max(5.0, 0.35 * speed)))

        return RoadInfo(
            lateral=lateral, half_width=half_w, heading_err=ang, road_align=float(seg @ h),
            off_road=abs(lateral) > half_w + 0.8,
            wrong_side=against_one_way or (not one_way and lateral < -0.6),
            speed_limit=lim if lim and lim > 1 else 20.0,
            dist_left_edge=half_w + lateral, dist_right_edge=half_w - lateral,
            dist_left_lane=(half_w + lateral) if one_way else (lateral + 0.3),
            dist_right_lane=half_w - lateral,
            target=target, curve_speed=curve_speed, near_err=near_ang,
            tlc_left=tlc_l, tlc_right=tlc_r,
        )

    def view(self, pos, heading, ahead=60.0, step=5.0):
        """The road ahead in the car's own frame (x = metres right, y = metres forward):
        road edges and the centre line, for the "fly's view" panel."""
        p = np.asarray(pos[:2], dtype=float)
        h = np.asarray(heading[:2], dtype=float); h /= (np.linalg.norm(h) + 1e-9)
        rc = np.array([h[1], -h[0]])
        a, b, t, proj, half_w = self._nearest_edge(p)
        seg = self.pos[b] - self.pos[a]; seg /= (np.linalg.norm(seg) + 1e-9)
        if seg @ h < 0:
            a, b, seg = b, a, -seg
        one_way = self.links[a].get(b, (None, 0.0))[0] is not None
        out = {"left": [], "right": [], "centre": [], "one_way": one_way}
        for k in range(int(ahead / step) + 1):
            c, d = self._point_ahead(a, b, proj, seg, k * step)
            r = np.array([d[1], -d[0]])
            for key, pt in (("left", c - r * half_w), ("right", c + r * half_w), ("centre", c)):
                q = pt - p
                out[key].append((float(q @ rc), float(q @ h)))
        return out

    def _point_ahead(self, a, b, start, seg, dist):
        """Point `dist` metres ahead along the road graph (and the road direction there)."""
        remaining, cur_pt, prev, nxt, d_seg = dist, start, a, b, seg
        while True:
            to_next = np.linalg.norm(self.pos[nxt] - cur_pt)
            if to_next >= remaining:
                return cur_pt + d_seg * remaining, d_seg
            remaining -= to_next
            cur_pt = self.pos[nxt].copy()
            nn = self._next_node(prev, nxt, d_seg)
            if nn is None:
                return cur_pt, d_seg
            prev, nxt = nxt, nn
            d_seg = self.pos[nxt] - self.pos[prev]
            d_seg = d_seg / (np.linalg.norm(d_seg) + 1e-9)

    def _curve_speed(self, a, b, seg, start, dist, lat_acc=3.5):
        """Walk the graph ahead; for each bend v = sqrt(a_lat * R), discounted by distance."""
        prev, nxt, d_prev, pt = a, b, seg, start
        travelled, v_best = 0.0, 40.0
        for _ in range(40):
            step = float(np.linalg.norm(self.pos[nxt] - pt))
            travelled += step
            if travelled > dist:
                break
            nn = self._next_node(prev, nxt, d_prev)
            if nn is None:
                break
            d_new = self.pos[nn] - self.pos[nxt]
            ln = float(np.linalg.norm(d_new))
            if ln < 1e-3:
                break
            d_new /= ln
            turn = math.acos(float(np.clip(d_prev @ d_new, -1, 1)))
            if turn > 0.05:
                R = max(3.0, 0.5 * (step + ln) / turn)
                v = math.sqrt(lat_acc * R)
                # you may arrive faster if the bend is far: v^2 + 2*decel*distance
                v_best = min(v_best, math.sqrt(v * v + 2 * 3.0 * travelled))   # brake early
            pt, prev, nxt, d_prev = self.pos[nxt].copy(), nxt, nn, d_new
        return v_best
