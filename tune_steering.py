"""
Search the steering-interface gains on the offline track (lane_sim.py) at the BeamMP server's
real control delay, scoring zig-zag as heavily as lane keeping. Best result -> data/best_drive_params.json
(drive.py loads it automatically).
"""
import json
import random

from drive import FlyDriver, DRIVE_PARAMS
from lane_sim import run

RANGES = dict(track_max=(90, 220), near_max=(100, 260), yaw_max=(120, 380), yaw_sat=(0.15, 0.6),
              decode=(70, 170), tlc_gain=(0.3, 1.0), smooth=(0.55, 0.8), predict=(1.2, 2.2))
CONDITIONS = ((55, 0.09), (80, 0.11))     # (km/h, game seconds per control step on the server)
random.seed(7)

fly = FlyDriver(learn=False)
fly.calibrate_bias()


def score(p):
    tot, parts = 0.0, []
    for kmh, pdt in CONDITIONS:
        r = run(fly, p, kmh, seconds=30, phys_dt=pdt)
        # out of lane / off road / flips per minute / side-to-side wiggle
        tot += 2 * r["out"] + 6 * r["off"] + r["flips"] / 100 + 0.5 * r["wiggle"]
        parts.append(f"{kmh}:{100*r['out']:.0f}%/{100*r['off']:.0f}% flips {r['flips']:.0f} wig {r['wiggle']:.2f}")
    return tot, " | ".join(parts)


# start from the best balanced settings of the first search
seeds = json.load(open("data/tune_candidates.json"))
best, best_s = None, 1e9
for name in ("c3", "c4"):
    sc, info = score(seeds[name])
    print(f"{name}       score {sc:.3f}  {info}", flush=True)
    if sc < best_s:
        best, best_s = seeds[name], sc
json.dump({k: round(v, 3) for k, v in best.items()}, open("data/best_drive_params.json", "w"), indent=1)
for it in range(14):
    # small random changes around the best so far
    cand = {k: min(max(v * random.uniform(0.8, 1.25), RANGES[k][0]), RANGES[k][1]) for k, v in best.items()}
    sc, info = score(cand)
    tag = ""
    if sc < best_s:
        best, best_s, tag = cand, sc, "  <-- best"
        json.dump({k: round(v, 3) for k, v in best.items()}, open("data/best_drive_params.json", "w"), indent=1)
    print(f"{it:2d}       score {sc:.3f}  {info}{tag}", flush=True)
print("BEST", json.dumps({k: round(v, 3) for k, v in best.items()}), f"score {best_s:.3f}")
