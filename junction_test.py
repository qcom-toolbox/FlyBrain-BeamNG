"""Drive a virtual car exactly along its lane on the real map (2 km, through junctions) and count how
often the fly's road sense jumps. Old 'nearest road' sense vs. the committed-route sense."""
import json, math, sys
import numpy as np
from beamngpy import BeamNGpy
from roads import RoadNet

port = int(sys.argv[1]) if len(sys.argv) > 1 else 25253
bng = BeamNGpy("localhost", port); bng.open(launch=False)
roads = RoadNet(bng)
start = json.loads(bng.control.queue_lua_command(
    "local v = be:getPlayerVehicle(0) local p, d = v:getPosition(), v:getDirectionVector() "
    "return jsonEncode({p.x, p.y, d.x, d.y})", response=True))
bng.disconnect()

def make_path(p0, h0):
    a, b, t, proj, hw = roads._nearest_edge(p0)
    if (roads.pos[b] - roads.pos[a]) @ h0 < 0: a, b, t = b, a, 1 - t
    seg = roads.pos[b] - roads.pos[a]; seg /= np.linalg.norm(seg)
    roads.route = []
    return [roads._point_ahead(a, b, proj, seg, float(k)) for k in range(0, 1000, 2)]

# start 15 drives just before junctions all over the map
rng = np.random.default_rng(0)
junction_nodes = [i for i in range(len(roads.ids)) if len(roads.links[i]) >= 3 and roads.rad[i] < 8]
starts = []
for j in rng.choice(junction_nodes, 15, replace=False):
    nb = next(iter(roads.links[j]))
    d = roads.pos[j] - roads.pos[nb]; d /= (np.linalg.norm(d) + 1e-9)
    starts.append((roads.pos[j] - d * 30, d))          # 30 m before the junction, heading into it
def drive(sense, path):
    jumps_h = jumps_l = wrong = off = 0
    prev = None
    lane = [c + np.array([d[1], -d[0]]) * 1.75 for c, d in path]   # right lane, exactly
    for k in range(len(lane) - 3):
        hd = lane[k + 3] - lane[k]                                # smooth heading: aim 6 m ahead
        hd = hd / (np.linalg.norm(hd) + 1e-9)
        r = sense((lane[k][0], lane[k][1], 0.0), (hd[0], hd[1], 0.0), 14.0)
        if prev:
            jumps_h += abs(r.heading_err - prev.heading_err) > 0.15
            jumps_l += abs(r.lateral - prev.lateral) > 1.0
        wrong += r.wrong_side; off += r.off_road
        prev = r
    return jumps_h, jumps_l, wrong, off

# old behaviour: nearest road segment every time (no route)
old = RoadNet.__new__(RoadNet); old.__dict__.update(roads.__dict__); old.route = []
def old_track(p, h):
    a, b, t, proj, hw = old._nearest_edge(p)
    if (old.pos[b] - old.pos[a]) @ h < 0: a, b, t = b, a, 1 - t
    return a, b, t, proj, hw
old._track = old_track
old._follow = old._next_node
new = RoadNet.__new__(RoadNet); new.__dict__.update(roads.__dict__); new.route, new.ri = [], 0

for name, net in (("old: nearest road", old), ("new: committed route", new)):
    tot = np.zeros(4, int)
    for p0, h0 in starts:
        path = make_path(p0, h0)
        net.route, net.ri = [], 0
        tot += drive(net.query, path)
    print(f"{name:22s} | target jumps {tot[0]:4d} | lane-position jumps {tot[1]:4d} | "
          f"falsely 'wrong side' {tot[2]:4d} | falsely 'off road' {tot[3]:4d}   (15 drives x 1 km)")

