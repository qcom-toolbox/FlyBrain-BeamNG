"""
Offline lane-keeping test track for tuning the fly's steering interface (no game needed).

A simple bicycle-model car drives a two-way road with straights, curves and S-bends. The real
fly brain (same FlyDriver.sense/think/act as in the game) steers it, with one control tick of
latency like in BeamNG. Reports how well it stays in its lane.

    python lane_sim.py                 # compare a few settings
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

from drive import FlyDriver, DRIVE_PARAMS, TICK_MS

HALF_W = 3.5          # road half width (two lanes of 3.5 m)
LANE_C = HALF_W / 2   # lane centre offset (right of the centre line)
CAR_HALF = 0.95       # car half width
WHEELBASE = 2.9


def make_road():
    # (length m, curvature 1/m, + = left)
    segs = [(80, 0), (120, 1 / 90), (60, 0), (100, -1 / 70), (40, 0), (70, 1 / 50), (70, -1 / 50),
            (120, 0), (150, -1 / 150), (60, 1 / 60), (100, 0), (90, 1 / 110), (200, 0)]
    pts, x, y, th = [], 0.0, 0.0, 0.0
    for L, k in segs:
        for _ in range(int(L / 0.5)):
            pts.append((x, y))
            th += k * 0.5
            x += 0.5 * math.cos(th); y += 0.5 * math.sin(th)
    return np.array(pts)


class Track:
    def __init__(self):
        self.c = make_road()
        d = np.diff(self.c, axis=0, append=self.c[-1:] * 2 - self.c[-2:-1])
        self.t = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.r = np.stack([self.t[:, 1], -self.t[:, 0]], 1)        # right normal

    def sense(self, p, h, v, i_hint, look_k=1.4):
        lo, hi = max(0, i_hint - 40), min(len(self.c), i_hint + 80)
        i = lo + int(np.argmin(np.linalg.norm(self.c[lo:hi] - p, axis=1)))
        lateral = float((p - self.c[i]) @ self.r[i])
        look = max(10.0, look_k * v)
        j = min(len(self.c) - 1, i + int(look / 0.5))
        target = self.c[j] + self.r[j] * LANE_C
        to_t = target - p
        he = math.atan2(h[0] * to_t[1] - h[1] * to_t[0], h @ to_t)
        jn = min(len(self.c) - 1, i + int(max(5.0, 0.35 * v) / 0.5))
        to_n = self.c[jn] + self.r[jn] * LANE_C - p
        ne = math.atan2(h[0] * to_n[1] - h[1] * to_n[0], h @ to_n)
        lat_vel = v * float(h @ self.r[i])
        d_l = lateral + 0.3 - 0.95
        d_r = HALF_W - lateral - 0.95
        tlc_l = max(0.0, d_l) / -lat_vel if lat_vel < -0.05 else 99.0
        tlc_r = max(0.0, d_r) / lat_vel if lat_vel > 0.05 else 99.0
        return i, dict(heading_err=he, near_err=ne, tlc_left=tlc_l, tlc_right=tlc_r, dist_left_lane=lateral + 0.3, dist_right_lane=HALF_W - lateral,
                       dist_left_edge=HALF_W + lateral, dist_right_edge=HALF_W - lateral, lateral=lateral)


def run(fly: FlyDriver, params: dict, speed_kmh=60.0, seconds=40.0, quiet=True, phys_dt=None):
    """phys_dt: game time that passes per control tick (real game at full speed: ~0.07-0.1 s)."""
    fly.P = {**DRIVE_PARAMS, **params}
    fly.b.reset(); fly.steer_s = 0.0
    tr = Track()
    v = speed_kmh / 3.6
    p = tr.c[0] + tr.r[0] * LANE_C; th = math.atan2(tr.t[0][1], tr.t[0][0])
    steer_cmd, steer_act, i = 0.0, 0.0, 0
    lat_err, out_ticks, off_road, yaw_rate = [], 0, 0, 0.0
    steers, yaws = [], []
    n = int(seconds * 1000 / TICK_MS)
    dt = phys_dt or TICK_MS / 1000
    for k in range(n):
        # forward model: sense from where the car WILL be when this decision takes effect
        tau = fly.P.get("predict", 0.0) * dt
        th_p = th + yaw_rate * tau
        p_p = p + v * tau * np.array([math.cos(th + yaw_rate * tau / 2), math.sin(th + yaw_rate * tau / 2)])
        h = np.array([math.cos(th_p), math.sin(th_p)])
        i_true, s_true = tr.sense(p, np.array([math.cos(th), math.sin(th)]), v, i, fly.P.get("look_k", 1.4))
        _, s = tr.sense(p_p, h, v, i, fly.P.get("look_k", 1.4))
        s["lateral_true"] = s_true["lateral"]
        i = i_true
        if i >= len(tr.c) - 30:
            break
        s.update(loom_L=0, loom_R=0, stop_urgency=0, go_drive=0.3, dopamine=0, back_up=0,
                 speed=v, yaw_rate=yaw_rate)
        fly.sense(s); fly.think()
        new_cmd, _, _ = fly.act(s, dt)
        # physics for this tick uses the PREVIOUS command (one tick of latency)
        for _ in range(10):
            sub = dt / 10
            steer_act += float(np.clip(steer_cmd - steer_act, -3 * sub, 3 * sub))   # steering rate limit
            delta = -steer_act * 0.55 / (1 + v / 25)        # BeamNG: + steering = turn right
            yaw_rate = v / WHEELBASE * math.tan(delta)
            th += yaw_rate * sub
            p = p + v * sub * np.array([math.cos(th), math.sin(th)])
        steer_cmd = new_cmd
        steers.append(new_cmd); yaws.append(yaw_rate)
        e = s["lateral_true"] - LANE_C
        lat_err.append(e)
        if abs(e) > LANE_C - CAR_HALF + 0.3:
            out_ticks += 1
        if abs(s["lateral_true"]) > HALF_W + 0.5:
            off_road += 1
    lat_err = np.array(lat_err)
    st = np.array(steers)
    big = st[np.abs(st) > 0.08]
    flips = int((np.diff(np.sign(big)) != 0).sum()) if len(big) > 1 else 0
    minutes = len(st) * dt / 60
    # zig-zag = fast side-to-side yaw: yaw-rate variation not explained by the road's own bends
    wiggle = float(np.abs(np.diff(np.array(yaws))).mean() / dt) if len(yaws) > 1 else 0.0
    return dict(rms=float(np.sqrt((lat_err ** 2).mean())), bias=float(lat_err.mean()),
                flips=flips / max(minutes, 1e-6), wiggle=wiggle, out=out_ticks / max(1, len(lat_err)),
                off=off_road / max(1, len(lat_err)), dist=int(i * 0.5))


CONFIGS = {
    "current": {},
    "stronger rotation sense": dict(yaw_max=240.0, yaw_sat=0.3),
    "more motor smoothing": dict(smooth=0.75),
    "rotation + smoothing": dict(yaw_max=240.0, yaw_sat=0.3, smooth=0.75),
    "rotation + smoothing + softer near": dict(yaw_max=240.0, yaw_sat=0.3, smooth=0.75, near_sat=0.4),
}

if __name__ == "__main__":
    fly = FlyDriver(learn=False)
    fly.calibrate_bias()
    only = sys.argv[1:]
    for name, cfg in CONFIGS.items():
        if only and name not in only:
            continue
        for kmh in (40, 70):
            t = time.time()
            r = run(fly, cfg, kmh)
            print(f"{name:34s} {kmh:3d} km/h | rms {r['rms']:.2f} m bias {r['bias']:+.2f} | out of lane {100 * r['out']:5.1f}% | "
                  f"off road {100 * r['off']:5.1f}% | steer flips {r['flips']:5.0f}/min | wiggle {r['wiggle']:.2f}", flush=True)
