"""Offline check of the fly's innate reflexes through the sensory/motor interface (no game)."""
import numpy as np
from drive import FlyDriver

fly = FlyDriver(learn=False)
base = dict(heading_err=0.0, dist_left_edge=3, dist_right_edge=3, dist_left_lane=1.5, dist_right_lane=1.5, loom_L=0, loom_R=0,
            stop_urgency=0, go_drive=0.6, dopamine=0)
def trial(**kw):
    s = {**base, **kw}; fly.b.reset(); fly.steer_s = 0
    for _ in range(6):
        fly.sense(s); fly.think(); out = fly.act()
    return tuple(round(x,2) for x in out), {k:round(v) for k,v in fly.rates.items()}
for he in [-0.4, -0.2, -0.05, 0, 0.05, 0.2, 0.4]:
    (st, th, br), _ = trial(heading_err=he)
    print(f"road target {'LEFT ' if he>0 else 'RIGHT' if he<0 else 'ahead'} {he:+.2f} rad -> steer {st:+.2f} thr {th:.2f} brk {br:.2f}")
print("near left edge  ", trial(dist_left_lane=0.2))
print("near right edge ", trial(dist_right_lane=0.2))
print("red light       ", trial(stop_urgency=1.0, go_drive=0))
print("car looming L   ", trial(loom_L=1.0, go_drive=0))
print("nothing to do   ", trial(go_drive=0))
print("go fast         ", trial(go_drive=1.0))
