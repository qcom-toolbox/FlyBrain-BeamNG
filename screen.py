"""
Screen sensory / visual-projection cell types: stimulate one side of each type and record how
the motor descending neurons respond. Used to pick input channels whose *innate* connectome
wiring already pushes the fly in a sensible direction. Writes data/screen.csv.
"""
import pandas as pd
import torch
from brain import FlyBrain

STIM_MS, HZ = 300, 120

b = FlyBrain()
OUT = {
    "turnL": torch.cat([b.neurons("DNa02", "left"), b.neurons("DNa01", "left")]),
    "turnR": torch.cat([b.neurons("DNa02", "right"), b.neurons("DNa01", "right")]),
    "walk": b.neurons("DNp09"),
    "back": b.neurons("MDN"),
    "escape": b.neurons("DNp01"),
}

a = b.ann
cand = a[a.super_class.isin(["sensory", "visual_projection"]) & a.cell_type.notna() & a.side.isin(["left", "right"])]
types = cand.groupby(["cell_type", "side"]).size()
types = types[types >= 2].index.tolist()
print(len(types), "groups to screen")

rows = []
for i, (ct, side) in enumerate(types):
    idx = b.neurons(ct, side)
    b.reset(); b.set_input(idx, HZ); b.run(STIM_MS)
    r = {k: b.read_rates(v, STIM_MS) for k, v in OUT.items()}
    r.update(cell_type=ct, side=side, n=len(idx))
    rows.append(r)
    if i % 25 == 0:
        print(i, ct, side, {k: round(v, 1) for k, v in r.items() if isinstance(v, float)})

df = pd.DataFrame(rows)
df["turn_bias"] = df.turnR - df.turnL
df.to_csv("data/screen.csv", index=False)
print(df.sort_values("turn_bias").head(10))
print(df.sort_values("turn_bias").tail(10))
print(df.sort_values("walk").tail(8))
print(df.sort_values("back").tail(8))
print(df.sort_values("escape").tail(8))
