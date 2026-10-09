"""
A whole fruit-fly brain (FlyWire connectome, 138k neurons) drives a car in BeamNG.drive.

  game state ──> sensory neurons (Poisson spikes) ──> connectome LIF sim ──> descending neurons ──> car
                                                         ^
                       dopamine (PAM reward / PPL1 punishment) + plasticity on motor-neuron inputs

Sensory encoding (innate wiring found by screen.py):
  LC10a-d     visual target tracking  -> ipsilateral turn (DNa01/DNa02)  : lookahead point on the road
  LPLC1/LT82b/LC16 (+ LLPC1 other side) -> turn away                       : lane line / road edge
  LPLC2       looming -> contralateral turn + giant fiber escape          : car / obstacle ahead
  LPC1        -> backward walking (MDN)                                   : red light / stop sign ahead
  LC31b, LC9  -> forward walking (DNp09 / P9)                             : "want to go faster"
  LPC1        also when stuck against something                           : "back up"
Motor decoding:
  steering = DNa01+DNa02 right - left,  throttle = DNp09,  brake = MDN + DNp01 (giant fiber)
  REVERSE: MDN is the fly's "moonwalker" backward-walking neuron. When the car is stopped and MDN
  keeps firing (with no red light / stop sign to wait at), the car shifts into reverse.

Usage:  python drive.py [--traffic 8] [--map west_coast_usa] [--no-learn] [--slowmo 0.5]
        python drive.py --beammp        # multiplayer: the fly gets its own car on your BeamMP server,
                                        # you (and friends) drive your own cars next to it
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Damage, Electrics

from brain import FlyBrain
from roads import RoadNet
from viz import BrainViz

HOME = r"C:\Program Files (x86)\Steam\steamapps\common\BeamNG.drive"
BEAMMP_LAUNCHER = os.path.expandvars(r"%APPDATA%\BeamMP-Launcher\BeamMP-Launcher.exe")
TECH_PORT = 25252
HERE = os.path.dirname(os.path.abspath(__file__))
# --fly-instance: a second, separate copy of the game just for the fly (own user folder, own
# BeamMP launcher copy logged in as guest, own ports) so you can play in your normal game at the same time
FLY_USERFOLDER = os.path.join(HERE, "fly_userfolder")
FLY_LAUNCHER_DIR = os.path.join(HERE, "fly_launcher")
FLY_LAUNCHER_PORT = 4446
FLY_TECH_PORT = 25253
FLY_GAME_SETTINGS = {
    "launcherPort": FLY_LAUNCHER_PORT,
    "GraphicDisplayModes": "Window", "GraphicDisplayResolutions": "1280 720",
    "GraphicOverallQuality": "Low", "GraphicMeshQuality": "Low", "GraphicTextureQuality": "Low",
    "GraphicLightingQuality": "Low", "GraphicShadowsQuality": "Low", "GraphicTerrainQuality": "Low",
    "GraphicPostfxQuality": "Low", "GraphicShaderQuality": "Low", "GraphicCloudsQuality": "Low",
    "GraphicClusteredQuality": "Low", "GraphicAntialias": 0, "GraphicDynMirrorsDetail": 0,
    "fpsLimit": 30, "fpsLimitEnabled": True, "fpsLimitBackgroundEnabled": False,
    "AudioMasterVol": 0.0,
}


def prepare_fly_instance():
    """Create the fly's game copy: launcher copy (own login = guest), settings (own launcher port,
    low graphics, small window, muted)."""
    import shutil
    os.makedirs(FLY_LAUNCHER_DIR, exist_ok=True)
    exe = os.path.join(FLY_LAUNCHER_DIR, "BeamMP-Launcher.exe")
    if not os.path.exists(exe):
        shutil.copy2(BEAMMP_LAUNCHER, exe)
    sdir = os.path.join(FLY_USERFOLDER, "current", "settings")
    os.makedirs(sdir, exist_ok=True)
    p = os.path.join(sdir, "settings.json")
    try:
        cur = json.load(open(p))
    except Exception:
        cur = {}
    cur.update(FLY_GAME_SETTINGS)
    json.dump(cur, open(p, "w"), indent=2)
    return exe
FLY_NAME = "flybrain"

PLAYER_CAR_LUA = """
local v = be:getPlayerVehicle(0)
if not v then return '' end
local name = v:getName()
if name == nil or name == '' then name = tostring(v:getId()) end
return name
"""
SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "learned_synapses.pt")
TICK_MS = 50.0           # brain time simulated per control step
# sensory/motor interface gains (tuned offline with lane_sim.py)
DRIVE_PARAMS = dict(track_max=180.0, track_sat=0.35, edge_max=160.0, edge_dist=1.2,
                    yaw_max=240.0, yaw_sat=0.3, decode=80.0, speed_soft=12.0, smooth=0.75,
                    near_max=220.0, near_sat=0.25, look_k=1.1, predict=1.5,
                    tlc_T0=1.5, tlc_gain=0.8)
_tuned = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "best_drive_params.json")
if os.path.exists(_tuned):
    DRIVE_PARAMS.update(json.load(open(_tuned)))
KMH = 3.6

SPAWNS = {
    "west_coast_usa": ((-717.121, 101, 118.675), (0, 0, 0.3826834, 0.9238795)),
    "italy": ((1186.4, 1306.7, 146.0), (0, 0, 0, 1)),
    "east_coast_usa": ((900.0, -600.0, 45.0), (0, 0, 0, 1)),
}

WORLD_LUA = """
local me = scenetree.findObject('__FLYCAR__')
if not me then return '{}' end
local p = me:getPosition()
local out = {sig = {}, cars = {}}
if core_trafficSignals and core_trafficSignals.getInstances then
  for _, s in ipairs(core_trafficSignals.getInstances()) do
    if s.pos:squaredDistance(p) < 4900 then
      local name, data = s:getState()
      out.sig[#out.sig + 1] = {s.pos.x, s.pos.y, s.dir.x, s.dir.y,
                               (data and data.action) or 'none', name or '', s.id}
    end
  end
end
for i = 0, be:getObjectCount() - 1 do
  local o = be:getObject(i)
  if o:getId() ~= me:getId() then
    local q = o:getPosition()
    if q:squaredDistance(p) < 4900 then
      local v = o:getVelocity()
      out.cars[#out.cars + 1] = {q.x, q.y, v.x, v.y}
    end
  end
end
return jsonEncode(out)
"""


# ======================================================================= the fly
class FlyDriver:
    def __init__(self, learn=True):
        self.b = FlyBrain()
        b = self.b
        self.inp = {
            "track_L": b.neurons(["LC10a", "LC10b", "LC10c-1", "LC10c-2", "LC10d"], "left"),
            "track_R": b.neurons(["LC10a", "LC10b", "LC10c-1", "LC10c-2", "LC10d"], "right"),
            # lane line / road edge on one side: "wall" neurons on that side (turn away) plus
            # "open space" LLPC1 on the other side (turn toward it) - no escape/brake side effects
            "edge_L": b.neurons(["LPLC1", "LT82b", "LC16"], "left"),
            "edge_R": b.neurons(["LPLC1", "LT82b", "LC16"], "right"),
            "loom_L": b.neurons("LPLC2", "left"),
            "loom_R": b.neurons("LPLC2", "right"),
            "stop": b.neurons("LPC1"),
            "go": b.neurons(["LC31b", "LC9"]),
            # optomotor / rotation sense: lobula-plate motion neurons (LLPC2 -> ipsilateral turn).
            # Car yawing left = world flowing right = right LLPC2 -> counter-steer right (damping)
            "yaw_L": b.neurons("LLPC2", "left"),
            "yaw_R": b.neurons("LLPC2", "right"),
            # near point (lane centre a few m ahead): LLPC1, strong clean ipsilateral turn
            "near_L": b.neurons("LLPC1", "left"),
            "near_R": b.neurons("LLPC1", "right"),
            "reward": b.neurons(prefix="PAM"),
            "punish": b.neurons(prefix="PPL1"),
        }
        self.out = {
            "turn_L": torch.cat([b.neurons("DNa02", "left"), b.neurons("DNa01", "left")]),
            "turn_R": torch.cat([b.neurons("DNa02", "right"), b.neurons("DNa01", "right")]),
            "walk": b.neurons("DNp09"),
            "back": b.neurons("MDN"),
            "escape": b.neurons("DNp01"),
        }
        for k, v in {**self.inp, **self.out}.items():
            assert len(v), f"no neurons for {k}"
        self.learn = learn
        if learn:
            n = b.enable_plasticity(torch.cat(list(self.out.values())))
            print(f"[fly] {n} synapses onto motor neurons are dopamine-plastic")
            if os.path.exists(SAVE):
                b.load_plastic_state(torch.load(SAVE))
                print("[fly] loaded learned synapses from", SAVE)
        self.steer_s = 0.0
        self.rates = {}
        self.P = dict(DRIVE_PARAMS)
        self.reverse = False
        self.thr_s = 0.0
        self.bias_L = self.bias_R = 0.0
        self.mdn_hold = 0.0
        self.rev_time = 0.0

    def sense(self, s: dict):
        """Set Poisson input rates (Hz) from the encoded world."""
        b, I = self.b, self.inp
        b.clear_inputs()
        P = self.P
        base = 10.0
        # road target bearing -> LC10, graded and saturating (no bang-bang)
        he = float(np.tanh(s["heading_err"] / P["track_sat"])) * P["track_max"]
        b.set_input(I["track_L"], base + max(he, 0.0))
        b.set_input(I["track_R"], base + max(-he, 0.0))
        nr = float(np.tanh(s.get("near_err", 0.0) / P["near_sat"])) * P["near_max"]
        b.set_input(I["near_L"], max(nr, 0.0))
        b.set_input(I["near_R"], max(-nr, 0.0))
        # lane lines / road edge
        # ... seen close by, OR seen coming: time to lane crossing (TLC) at the current heading
        T0 = P["tlc_T0"]
        tl = float(np.clip((T0 - s.get("tlc_left", 99.0)) / T0, 0.0, 1.0))
        tr = float(np.clip((T0 - s.get("tlc_right", 99.0)) / T0, 0.0, 1.0))
        b.set_input(I["edge_L"], P["edge_max"] * max(1.0 - s["dist_left_lane"] / P["edge_dist"], P["tlc_gain"] * tl, 0.0))
        b.set_input(I["edge_R"], P["edge_max"] * max(1.0 - s["dist_right_lane"] / P["edge_dist"], P["tlc_gain"] * tr, 0.0))
        # rotation (yaw rate, + = turning left) -> optomotor counter-steer
        w = float(np.tanh(s.get("yaw_rate", 0.0) / P["yaw_sat"])) * P["yaw_max"]
        b.set_input(I["yaw_R"], max(w, 0.0))
        b.set_input(I["yaw_L"], max(-w, 0.0))
        b.set_input(I["loom_L"], 160.0 * s["loom_L"])
        b.set_input(I["loom_R"], 160.0 * s["loom_R"])
        b.set_input(I["stop"], 150.0 * max(s["stop_urgency"], s.get("back_up", 0.0)))
        b.set_input(I["go"], 140.0 * s["go_drive"])
        b.set_input(I["reward"], 120.0 * max(s["dopamine"], 0.0))
        b.set_input(I["punish"], 120.0 * max(-s["dopamine"], 0.0))

    def think(self, ms=TICK_MS):
        self.b.clear_counts()
        self.b.run(ms)
        self.rates = {k: self.b.read_rates(v, ms) for k, v in self.out.items()}
        return self.rates

    def act(self, s=None, dt_wall=0.05):
        r = self.rates
        P = self.P
        raw = ((r["turn_R"] - self.bias_R) - (r["turn_L"] - self.bias_L)) / P["decode"]
        v = s.get("speed", 0.0) if s else 0.0
        gain = 1.0 / (1.0 + v / P["speed_soft"])
        a = P["smooth"]
        self.steer_s = a * self.steer_s + (1 - a) * float(np.tanh(raw)) * gain
        fwd = float(np.clip(r["walk"] / 15.0, 0, 1))
        back = float(np.clip((r["back"] + 2.0 * r["escape"]) / 40.0, 0, 1))
        speed = s["speed"] if s else 0.0
        may_reverse = s is not None and s["stop_urgency"] < 0.3
        # reverse gear state machine, driven by MDN (backward walking) vs P9 (forward walking)
        if not self.reverse:
            self.mdn_hold = self.mdn_hold + dt_wall if (speed < 0.8 and r["back"] > 20 and may_reverse) else 0.0
            if self.mdn_hold > 0.6:
                self.reverse, self.rev_time = True, 0.0
        else:
            self.rev_time += dt_wall
            if (r["walk"] > r["back"] + 10 and self.rev_time > 1.0) or self.rev_time > 4.0:
                self.reverse, self.mdn_hold = False, 0.0
        if self.reverse:
            # backward walking drives the car backwards; turning the body left while reversing
            # means steering the wheels the other way
            return -self.steer_s, 0.0, max(back, 0.35)   # arcade gearbox: brake at standstill = reverse
        # throttle ramps up smoothly (a pedal, not a switch): jumping 0 -> full spins the wheels and
        # traction control brakes them; it may drop quickly. Gentler when pulling away.
        if fwd > self.thr_s:
            self.thr_s += 0.15 * (fwd - self.thr_s)
        else:
            self.thr_s += 0.5 * (fwd - self.thr_s)
        throttle = min(self.thr_s, 0.6 if speed < 4.0 else 1.0)
        brake = back
        if brake > 0.15:
            throttle *= 0.2
        return self.steer_s, throttle, brake

    def calibrate_bias(self, seconds=3.0):
        """Measure resting turn-neuron imbalance with a straight road ahead (a 'set point')."""
        s = dict(heading_err=0.0, dist_left_edge=3, dist_right_edge=3, dist_left_lane=1.5, dist_right_lane=1.5, loom_L=0, loom_R=0,
                 stop_urgency=0, go_drive=0.5, dopamine=0, back_up=0)
        L = R = 0.0; n = int(seconds * 1000 / TICK_MS)
        for _ in range(n):
            self.sense(s); r = self.think(); L += r["turn_L"]; R += r["turn_R"]
        self.bias_L, self.bias_R = L / n, R / n
        print(f"[fly] resting turn neurons L={self.bias_L:.1f} Hz R={self.bias_R:.1f} Hz (subtracted)")

    def reinforce(self, dopamine: float):
        if self.learn:
            self.b.apply_dopamine(dopamine)

    def save(self):
        if self.learn:
            torch.save(self.b.plastic_state(), SAVE)


# ================================================================ dopamine system
class Dopamine:
    """Turns driving events into a reward signal. + = PAM (reward), - = PPL1 (punishment)."""

    def __init__(self):
        self.last_damage = 0.0
        self.slow_time = 0.0
        self.baseline = 0.0
        self.passed = set()          # signal ids already judged
        self.events = []
        self.total = 0.0
        self.crashed = False
        self.close_flag = False
        self.wrong_flag = False
        self.flip_flag = False
        self.crash_cd = 0.0
        self.last_steer = 0.0
        self.last_sign = 0
        self.flips = []
        self.clock = 0.0
        self.weave_cd = 0.0

    def step(self, s: dict, dt: float) -> float:
        r = 0.0
        ev = []
        v = s["speed"]
        # crash: any new damage. scaled by how bad it is
        dmg = s["damage"] - self.last_damage
        self.last_damage = s["damage"]
        self.crashed = False
        self.crash_cd = max(0.0, self.crash_cd - dt)
        if self.crash_cd > 0:
            dmg = 0.0                                    # same impact, already judged
        if dmg > 800:                                    # real crash -> big loss
            r -= 20.0
            ev.append("CRASH! (-20)")
            self.crashed = True
            self.crash_cd = 3.0
        elif dmg > 30:                                   # scrape / bump
            r -= 2.0 + dmg / 200.0
            ev.append(f"bump (-{2.0 + dmg / 200.0:.1f})")
            self.crash_cd = 1.0
        # too close to another car (any direction)
        if s["nearest_car"] < 3.0:
            r -= 2.0 * dt * 10 * (3.0 - s["nearest_car"]) / 3.0
            if s["nearest_car"] < 1.5 and not self.close_flag:
                ev.append("TOO CLOSE TO A CAR (-)")
        self.close_flag = s["nearest_car"] < 1.5
        # reversing out of a stuck spot
        if s["reversing"] and s["speed"] > 1.0 and s["back_up"] > 0.3:
            r += 0.3 * dt * 10
        # off the road
        if s["off_road"]:
            r -= 1.5 * dt * 10
            if not s["was_off_road"]:
                r -= 4.0; ev.append("LEFT THE ROAD (-4)")
        else:
            # keeping up with the road: on road, aligned -> more speed = more dopamine (to 140 km/h)
            align = max(0.0, s["road_align"])
            pace = min(v * KMH, 140.0) / 60.0
            r += 0.6 * dt * 10 * align * pace
            # centred in its own lane
            r += 0.5 * dt * 10 * max(0.0, 1.0 - abs(s["lane_err"]) / 1.2)
        # smooth, straight driving vs zig-zag
        dsteer = abs(s["steer"] - self.last_steer)
        self.last_steer = s["steer"]
        r -= 0.6 * dt * 10 * max(0.0, dsteer - 0.05)                  # jerky steering
        if abs(s["steer"]) > 0.15:
            sgn = 1 if s["steer"] > 0 else -1
            if sgn != self.last_sign:
                self.flips.append(self.clock)
                self.last_sign = sgn
        self.clock += dt
        self.flips = [t for t in self.flips if self.clock - t < 4.0]
        self.weave_cd = max(0.0, self.weave_cd - dt)
        if len(self.flips) >= 4 and self.weave_cd == 0:
            r -= 3.0; ev.append("ZIG-ZAG (-3)")
            self.weave_cd = 4.0
        if (not s["off_road"] and abs(s["yaw_rate"]) < 0.05 and s["road_align"] > 0.97
                and abs(s["lane_err"]) < 0.6 and v * KMH > 15):
            r += 0.25 * dt * 10                                        # steady and straight
        # wrong side of the road / against a one-way
        if s["wrong_side"] and not s["off_road"]:
            r -= 1.5 * dt * 10
            if not self.wrong_flag:
                r -= 3.0; ev.append("CROSSED INTO THE OTHER LANE (-3)")
        self.wrong_flag = s["wrong_side"] and not s["off_road"]
        # real (air) speed under 10 km/h: wheels spinning or a locked car earn nothing
        if s["airspeed"] * KMH < 10 and not (s["stop_urgency"] > 0.3 or s["blocked"]):
            r = min(r, 0.0) - 0.2 * dt * 10
            if s["wheelspeed"] * KMH > 20:
                r -= 0.5 * dt * 10          # spinning wheels, going nowhere
        # not going anywhere (stopped, crawling < 10 km/h, or wiggling left/right in place) with no
        # reason to wait -> a malus that keeps growing the longer it lasts
        must_stop = s["stop_urgency"] > 0.3 or s["blocked"]
        going_nowhere = (v * KMH < 10 or s["progress"] < 8.0) and not must_stop
        if going_nowhere:
            self.slow_time += dt
            if self.slow_time > 1.5:
                r -= 0.4 * dt * 10 * min(3.0, (1.0 + 0.3 * self.slow_time) ** 1.5)
                if int(self.slow_time) % 5 == 0 and int(self.slow_time - dt) % 5 != 0:
                    ev.append(f"not moving for {self.slow_time:.0f}s (growing -)")
        else:
            self.slow_time = 0.0
        # waiting correctly at a red light / stop sign
        if must_stop and v * KMH < 3 and s["stop_urgency"] > 0.3:
            r += 0.3 * dt * 10
        # faster than 140 km/h: dopamine drops, more and more steeply
        over = v * KMH - 140.0
        if over > 0:
            r -= 0.02 * dt * 10 * over ** 1.6
        # tailgating: car ahead less than 1 s away
        if s["headway"] < 1.0 and v > 3:
            r -= 0.4 * dt * 10
        # harsh driving (sideways g's)
        if abs(s["lat_acc"]) > 7.0:
            r -= 0.3 * dt * 10
        # flipped over
        if s["upside_down"] and not self.flip_flag:
            r -= 10.0; ev.append("ROLLED OVER (-10)")
        self.flip_flag = s["upside_down"]
        # traffic signals passed this tick
        for sig_id, kind, speed_at in s["signals_passed"]:
            if sig_id in self.passed:
                continue
            self.passed.add(sig_id)
            if kind == "stop":
                r -= 10.0; ev.append("RAN A RED LIGHT (-10)")
            elif kind == "briefStop" and s["min_speed_before"].get(sig_id, 99) * KMH > 5:
                r -= 6.0; ev.append("ROLLED THROUGH STOP SIGN (-6)")
            elif kind in ("briefStop", "none", "go", "alert"):
                r += 2.0; ev.append("crossed intersection legally (+2)")
        self.events = ev
        self.total += r
        # learning signal = reward prediction error vs running baseline
        rpe = r - self.baseline
        self.baseline = 0.99 * self.baseline + 0.01 * r
        return float(np.clip(r, -15, 5)), float(np.clip(rpe, -5, 5))


# ===================================================================== world
class World:
    def __init__(self, bng, car, roads: RoadNet):
        self.bng, self.car, self.roads = bng, car, roads
        self.was_off = False
        self.sig_prev = {}        # id -> relative distance (negative = before the line)
        self.min_speed_before = {}
        self.prev_vel = np.zeros(2)
        self.prev_yaw = None
        self.tick_game = 0.05
        self.stuck_t = 0.0
        self.immobile_t = self.flip_t = self.dead_t = 0.0
        self.trail = []
        self.off_t = 0.0
        self.push_t = 0.0
        self.noprog_t = 0.0
        self.wait_t = 0.0
        self.lost_t = 0.0
        self.off_rate = 0.0
        self.prev_off = 0.0
        self.last_throttle = 0.0
        self.cars_abs = []
        self.dt_wall = 0.05

    def _progress(self, pos, dt):
        """Distance actually covered over the last ~3 s of game time (wiggling doesn't count)."""
        self.trail.append((pos[:2].copy(), dt))
        tot = 0.0
        while len(self.trail) > 2 and sum(t for _, t in self.trail) > 3.0:
            self.trail.pop(0)
        return float(np.linalg.norm(self.trail[-1][0] - self.trail[0][0]))

    def snapshot(self, dt):
        car = self.car
        car.sensors.poll()
        st = car.state
        pos = np.array(st["pos"]); d = np.array(st["dir"]); vel = np.array(st["vel"])
        up = np.array(st["up"])
        h = d[:2] / (np.linalg.norm(d[:2]) + 1e-9)
        speed = float(np.linalg.norm(vel[:2]))
        acc = (vel[:2] - self.prev_vel) / max(dt, 1e-3); self.prev_vel = vel[:2]
        lat_acc = float(acc @ np.array([-h[1], h[0]]))
        yaw = math.atan2(h[1], h[0])
        yaw_rate = 0.0 if self.prev_yaw is None else             math.atan2(math.sin(yaw - self.prev_yaw), math.cos(yaw - self.prev_yaw)) / max(dt, 1e-3)
        self.prev_yaw = yaw
        road = self.roads.query(pos, d, speed, DRIVE_PARAMS.get("look_k", 1.4))
        # forward model (efference copy): the fly senses the road from where the car WILL be when
        # this decision takes effect (~1.5 control steps later); rewards still use the true position
        self.tick_game = 0.8 * self.tick_game + 0.2 * min(max(dt, 0.02), 0.25)
        tau = DRIVE_PARAMS.get("predict", 1.5) * self.tick_game
        yaw_p = yaw + yaw_rate * tau
        mid = yaw + yaw_rate * tau / 2
        pos_p = pos.copy()
        pos_p[:2] = pos[:2] + speed * tau * np.array([math.cos(mid), math.sin(mid)])
        dir_p = np.array([math.cos(yaw_p), math.sin(yaw_p), 0.0])
        seen = self.roads.query(pos_p, dir_p, speed, DRIVE_PARAMS.get("look_k", 1.4))

        try:
            w = json.loads(self.bng.control.queue_lua_command(
                WORLD_LUA.replace("__FLYCAR__", self.car.vid), response=True) or "{}")
        except Exception:
            w = {}

        # ---- traffic signals ahead
        stop_urg, passed = 0.0, []
        for sx, sy, dx, dy, action, name, sid in w.get("sig", []):
            sdir = np.array([dx, dy]); sdir /= (np.linalg.norm(sdir) + 1e-9)
            if sdir @ h < 0.7:            # signal controls traffic going our way only
                continue
            rel = float((pos[:2] - np.array([sx, sy])) @ sdir)    # <0 before the line
            lat = abs(float((pos[:2] - np.array([sx, sy])) @ np.array([-sdir[1], sdir[0]])))
            if lat > 12:
                continue
            prev = self.sig_prev.get(sid)
            if rel < 0:
                self.min_speed_before[sid] = min(self.min_speed_before.get(sid, 99.0), speed) \
                    if -rel < 15 else self.min_speed_before.get(sid, 99.0)
                if action in ("stop", "briefStop"):
                    stop_dist = speed ** 2 / (2 * 5.0) + 4.0          # comfortable braking
                    stop_urg = max(stop_urg, float(np.clip((stop_dist + 8 - (-rel)) / 15.0, 0.1, 1.0))
                                   if -rel < 60 else 0.0)
                    if action == "briefStop" and self.min_speed_before.get(sid, 99) < 1.0:
                        stop_urg = 0.0                                # already stopped, may go
            if prev is not None and prev < 0 <= rel and speed > 1.0:
                passed.append((sid, action, speed))
            if rel > 20:
                self.min_speed_before.pop(sid, None)
            self.sig_prev[sid] = rel

        # ---- other cars: looming / headway
        loom_L = loom_R = 0.0
        headway, blocked = 99.0, False
        nearest = 99.0
        view_cars = []
        self.cars_abs = [(c[0], c[1]) for c in w.get("cars", [])]
        right = np.array([h[1], -h[0]])
        for cx, cy, vx, vy in w.get("cars", []):
            rel = np.array([cx, cy]) - pos[:2]
            ahead = float(rel @ h); side = float(rel @ right)
            if -10 < ahead < 70 and abs(side) < 25:
                view_cars.append((side, ahead))
            # approx. gap between car bodies (cars ~4.7 x 1.9 m)
            nearest = min(nearest, max(abs(ahead) - 4.7, abs(side) - 1.9, 0.0))
            if max(abs(ahead) - 4.7, abs(side) - 1.9, 0.0) < 1.0 and self.last_throttle < 0.3:
                blocked = True                    # boxed in by a car right next to it (and not pushing into it)
            if ahead < 0 or abs(side) > 3.5 + ahead * 0.15:
                continue
            closing = speed - float(np.array([vx, vy]) @ h)
            ttc = (ahead - 4.5) / closing if closing > 0.3 else 99.0
            headway = min(headway, (ahead - 4.5) / max(speed, 0.5))
            if ahead < 12 and closing < 1:
                blocked = True                                       # queued behind a car
            loom = float(np.clip((3.0 - ttc) / 3.0, 0, 1)) if ttc < 3 else 0.0
            loom = max(loom, float(np.clip((10 - ahead) / 10, 0, 1)) * (speed > 2))
            if side > 0:
                loom_R = max(loom_R, loom)
            else:
                loom_L = max(loom_L, loom)

        desired = min(85 / KMH, road.curve_speed)
        go = float(np.clip((desired - speed) / 8.0, 0, 1))
        over = float(np.clip((speed - desired) / 6.0, 0, 1))   # too fast for the bend -> slow down
        stop_urg = max(stop_urg, 0.6 * over)
        go *= (1 - stop_urg) * (1 - max(loom_L, loom_R))

        dmg = car.sensors["damage"].data.get("damage", 0.0)
        el = car.sensors["electrics"].data
        airspeed = float(el.get("airspeed", speed) or 0.0)
        wheelspeed = float(el.get("wheelspeed", speed) or 0.0)
        s = dict(
            pos=pos, speed=speed, heading_err=seen.heading_err, near_err=seen.near_err, road_align=road.road_align,
            lane_err=(road.lateral - (0 if road.wrong_side else road.half_width * 0.5)),
            off_road=road.off_road, was_off_road=self.was_off, wrong_side=road.wrong_side,
            speed_limit=road.speed_limit, dist_left_edge=road.dist_left_edge,
            dist_left_lane=seen.dist_left_lane, dist_right_lane=seen.dist_right_lane,
            tlc_left=seen.tlc_left, tlc_right=seen.tlc_right,
            airspeed=airspeed, wheelspeed=wheelspeed,
            engine_running=float(el.get("engineRunning", 1) or 0) > 0,
            dist_right_edge=road.dist_right_edge, loom_L=loom_L, loom_R=loom_R,
            stop_urgency=stop_urg, blocked=blocked, headway=headway, go_drive=go,
            damage=dmg, lat_acc=lat_acc, yaw_rate=yaw_rate, upside_down=up[2] < 0.2, curve_speed=road.curve_speed,
            progress=self._progress(pos, dt),
            signals_passed=passed, min_speed_before=dict(self.min_speed_before), dopamine=0.0,
        )
        self.was_off = road.off_road
        wall = self.dt_wall
        self.stuck_t = self.stuck_t + wall if (speed < 0.5 and not blocked and stop_urg < 0.3) else 0.0
        self.off_t = self.off_t + wall if road.off_road else 0.0
        # pushing forward but not moving (against a wall / car) -> urge to back up
        self.push_t = self.push_t + wall if (speed < 0.5 and self.last_throttle > 0.3) else max(0.0, self.push_t - wall)
        facing_off = road.off_road and road.road_align < 0.3
        # anti-stuck step 1: no real progress for 3 s (and no reason to wait) -> strong urge to back up
        waiting = stop_urg > 0.3 or blocked
        self.noprog_t = self.noprog_t + wall if (s["progress"] < 2.0 and not waiting) else 0.0
        s["back_up"] = max(float(np.clip(self.push_t / 1.5, 0, 1)) if self.push_t > 1.0 else 0.0,
                           0.8 if facing_off and speed < 1 else 0.0,
                           1.0 if 3.0 < self.noprog_t < 6.0 else 0.0)
        # how far off the road, and whether it's getting back
        off_dist = max(0.0, abs(road.lateral) - road.half_width)
        self.off_rate = 0.8 * self.off_rate + 0.2 * (off_dist - self.prev_off) / max(wall, 1e-3)
        self.prev_off = off_dist
        s["off_dist"] = off_dist
        s["returning"] = self.off_rate < -0.3
        s["waiting"] = waiting
        s["nearest_car"] = nearest
        s["view_cars"] = view_cars
        s["view_pose"] = (pos_p, dir_p)
        return s


# ====================================================================== setup
def setup_singleplayer(args):
    bng = BeamNGpy("localhost", TECH_PORT, home=HOME, binary="Bin64/BeamNG.drive.x64.exe")
    bng.open(launch=True)
    scn = Scenario(args.map, "fly_brain_drive")
    car = Vehicle("fly", model=args.car, license="FLYBRAIN", color="Yellow")
    pos, rot = SPAWNS.get(args.map, SPAWNS["west_coast_usa"])
    scn.add_vehicle(car, pos=pos, rot_quat=rot)
    scn.make(bng)
    bng.scenario.load(scn)
    bng.scenario.start()
    if args.traffic > 0:
        bng.control.queue_lua_command(
            f"gameplay_traffic.setupTraffic({args.traffic}, 0, {{ignoreDelete = true}})")
    return bng, car


def _try_connect(port=None):
    try:
        bng = BeamNGpy("localhost", port or TECH_PORT, home=HOME)
        bng.open(launch=False)
        # timeout so a frozen game raises an error (and gets restarted) instead of hanging forever
        try:
            bng.connection.skt.skt.settimeout(120)     # beamngpy wraps the real socket
        except Exception:
            pass
        return bng
    except Exception:
        return None


def setup_beammp(args):
    """BeamMP: you join your (private) server and drive your own car. The fly gets its OWN car,
    spawned on the road next to you; BeamMP syncs it to everyone as your second vehicle.
    The server must allow 2+ cars per player (MaxCars in ServerConfig.toml)."""
    tport = FLY_TECH_PORT if args.fly_instance else TECH_PORT
    bng = _try_connect(tport)
    if bng is None:
        if not os.path.exists(BEAMMP_LAUNCHER):
            raise SystemExit(f"BeamMP launcher not found at {BEAMMP_LAUNCHER}")
        if args.fly_instance:
            exe = prepare_fly_instance()
            cmd = [exe, "--port", str(FLY_LAUNCHER_PORT),
                   "--user-path", FLY_USERFOLDER,          # launcher adds "\current" itself
                   "--", "-tcom", "-tport", str(tport), "-userpath", FLY_USERFOLDER]
            print("[beammp] starting the fly's own copy of BeamMP (separate from your game)...")
        else:
            exe = BEAMMP_LAUNCHER
            cmd = [exe, "--", "-tcom", "-tport", str(tport)]
            print("[beammp] starting BeamMP with the control port open (-tcom)...")
        # everything after "--" is passed to the game: open the BeamNGpy control port
        subprocess.Popen(cmd, cwd=os.path.dirname(exe),
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        for _ in range(180):
            time.sleep(2)
            bng = _try_connect(tport)
            if bng is not None:
                break
        else:
            raise SystemExit("[beammp] could not connect to the game. If BeamMP was already running "
                             "without the control port, close it and run this again.")
    print("[beammp] connected to the game.")
    if args.server:
        # wait for BeamMP's mod to be loaded, then make sure we are logged in (guest is fine)
        for _ in range(90):
            ok = bng.control.queue_lua_command("return tostring(MPCoreNetwork ~= nil)", response=True)
            if ok == "true":
                break
            time.sleep(2)
        if bng.control.queue_lua_command("return tostring(MPCoreNetwork.isLoggedIn())", response=True) != "true":
            print("[beammp] logging in to BeamMP as guest...")
            bng.control.queue_lua_command("MPCoreNetwork.login()")
            for _ in range(30):
                time.sleep(2)
                if bng.control.queue_lua_command("return tostring(MPCoreNetwork.isLoggedIn())",
                                                 response=True) == "true":
                    break
            time.sleep(2)
        host, _, port = args.server.partition(":")
        port = int(port or 30814)
        print(f"[beammp] joining server {host}:{port} ...")
        bng.control.queue_lua_command(f"MPCoreNetwork.connectToServer('{host}', {port}, 'Fly Brain Training', true)")
        for _ in range(150):
            time.sleep(2)
            st = bng.control.queue_lua_command(
                "return tostring(MPCoreNetwork.isMPSession()) .. ',' .. tostring(getMissionFilename())",
                response=True) or ""
            if st.startswith("true,") and st.split(",", 1)[1] not in ("", "nil"):
                break
        else:
            raise SystemExit("[beammp] could not join the server (is it running? are you logged in to "
                             "BeamMP or playing as guest in the launcher?)")
        print("[beammp] on the server, level:", st.split(",", 1)[1])
        time.sleep(8)          # let the world finish loading
    if args.solo:
        bng_car = _spawn_fly_car(bng, args, stay_in=True, near=None)
        _spawn_traffic(bng, args)
        return bng_car
    print("[beammp] >>> In the game: Multiplayer -> Direct Connect to your server, then spawn YOUR car. <<<"
          if not args.server else "[beammp] >>> Spawn YOUR car (vehicle menu). <<<")
    print("[beammp]     The fly's car appears on the road in front of you.")

    # wait until the player is on the server sitting in a car
    shown = False
    while True:
        try:
            me = bng.control.queue_lua_command(PLAYER_CAR_LUA, response=True) or ""
        except Exception:
            me = ""
        if me and me != "nil":
            break
        if not shown:
            print("[beammp] waiting for you to spawn your car...")
            shown = True
        time.sleep(2)
    time.sleep(3)
    return _spawn_fly_car(bng, args, stay_in=False, near=True)


def _spawn_fly_car(bng, args, stay_in: bool, near):
    """Spawn the fly's own car on a road. near=True: ~25 m ahead of the player's car, then the
    player is put back in their car. stay_in=True (solo training): the fly's car is the player car."""
    roads = RoadNet(bng)
    my_id = None
    if near:
        p = json.loads(bng.control.queue_lua_command(
            "local v = be:getPlayerVehicle(0) local p, d = v:getPosition(), v:getDirectionVector() "
            "return jsonEncode({p.x, p.y, p.z, d.x, d.y, v:getId()})", response=True))
        px, py, pz, dx, dy, my_id = p
        ahead = (px + dx * 25, py + dy * 25, pz)
    else:
        # solo: start from the camera position (the map's spawn point)
        px, py, pz, dx, dy = json.loads(bng.control.queue_lua_command(
            "local p, d = core_camera.getPosition(), core_camera.getForward() "
            "return jsonEncode({p.x, p.y, p.z, d.x, d.y})", response=True))
        ahead = (px, py, pz)
    pos, rot = roads.road_pose(ahead, (dx, dy, 0))
    # remove a fly car left over from a previous run
    bng.control.queue_lua_command(f"local o = scenetree.findObject('{FLY_NAME}') if o then o:delete() end")
    time.sleep(1)
    bng.vehicles.spawn(Vehicle(FLY_NAME, model=args.car, license="FLYBRAIN", color="Yellow"),
                       pos, rot, cling=True, connect=False)
    time.sleep(1)
    # the game may rename the car (e.g. after its plate): look up its real name, then connect
    real = bng.control.queue_lua_command(
        f"local o = scenetree.findObject('{FLY_NAME}') return o and o:getName() or ''", response=True)
    car = bng.vehicles.get_current().get(real)
    if car is None:
        raise SystemExit("[beammp] could not find the fly's car after spawning it.")
    car.connect(bng)
    car.teleport(pos, rot, reset=True)             # exact road pose (verified convention)
    if stay_in:
        bng.control.queue_lua_command(f"local v = scenetree.findObject('{car.vid}') if v then be:enterVehicle(0, v) end")
    elif my_id is not None:
        bng.control.queue_lua_command(f"local v = be:getObjectByID({int(my_id)}) if v then be:enterVehicle(0, v) end")
    time.sleep(3)
    if scenetree_missing(bng, FLY_NAME):
        raise SystemExit("[beammp] the fly's car was removed by the server. Set MaxCars = 2 (or more) "
                         "in the server's ServerConfig.toml and restart the server.")
    print(f"[beammp] the fly is driving its own yellow '{args.car}' (plate FLYBRAIN)."
          + ("" if stay_in else " You are back in your car."))
    return bng, car


def _spawn_traffic(bng, args):
    """AI traffic around the fly. On BeamMP it is spawned by the fly's game and synced to everyone
    (counts toward the server's MaxCars per player)."""
    if args.traffic <= 0:
        return
    bng.control.queue_lua_command(
        f"gameplay_traffic.setupTraffic({args.traffic}, 0, {{ignoreDelete = true}})")
    time.sleep(25)          # traffic cars load one by one
    n = bng.control.queue_lua_command(
        "local n = 0 for _, v in pairs(gameplay_traffic.getTrafficData() or {}) do n = n + 1 end return tostring(n)",
        response=True)
    print(f"[beammp] AI traffic: {n} cars")


def scenetree_missing(bng, name):
    r = bng.control.queue_lua_command(f"return tostring(scenetree.findObject('{name}') ~= nil)", response=True)
    return r != "true"


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="west_coast_usa")
    ap.add_argument("--car", default="etk800")
    ap.add_argument("--traffic", type=int, default=6, help="number of AI cars (0 = empty roads)")
    ap.add_argument("--no-learn", action="store_true")
    ap.add_argument("--slowmo", type=float, default=0.0,
                    help="game speed (0 = auto-match brain speed)")
    ap.add_argument("--no-viz", action="store_true", help="don't open the brain window")
    ap.add_argument("--beammp", action="store_true",
                    help="multiplayer: the fly gets its own car on your BeamMP server, next to you")
    ap.add_argument("--keep-car", action="store_true", help="BeamMP: leave the fly's car on the server when stopping")
    ap.add_argument("--server", default="", help="BeamMP: join this server automatically, e.g. YOUR_SERVER_IP:30814")
    ap.add_argument("--fly-instance", action="store_true",
                    help="BeamMP: run the fly in its OWN copy of the game (you can play in yours at the same time)")
    ap.add_argument("--solo", action="store_true",
                    help="BeamMP: unattended training, no human player needed (the fly's car is the player car)")
    ap.add_argument("--minutes", type=float, default=0, help="stop after N minutes (0 = forever)")
    args = ap.parse_args()
    if args.server or args.solo:
        args.beammp = True

    fly = FlyDriver(learn=not args.no_learn)
    fly.calibrate_bias()

    if args.beammp:
        bng, car = setup_beammp(args)
    else:
        bng, car = setup_singleplayer(args)
    car.sensors.attach("damage", Damage())
    car.sensors.attach("electrics", Electrics())
    car.set_shift_mode("arcade")
    # make sure traffic lights run
    bng.control.queue_lua_command("if core_trafficSignals then core_trafficSignals.setActive(true) end")

    # leave GPU time for the brain: cap the game's frame rate (restored on exit)
    old_fps = bng.control.queue_lua_command(
        "return tostring(settings.getValue('fpsLimit')) .. ',' .. tostring(settings.getValue('fpsLimitEnabled'))",
        response=True)
    if not args.fly_instance:
        bng.control.queue_lua_command("settings.setValue('fpsLimit', 45); settings.setValue('fpsLimitEnabled', true)")
    roads = RoadNet(bng)
    world = World(bng, car, roads)
    dop = Dopamine()
    time.sleep(2)

    # brain speed calibration -> pick game speed so the brain keeps up
    t0 = time.time()
    fly.think(); fly.think()
    torch.cuda.synchronize()
    brain_ratio = (2 * TICK_MS / 1000) / (time.time() - t0)
    if args.beammp:
        game_speed = 1.0          # can't slow down time on a server
        if brain_ratio < 1.0:
            print(f"[main] WARNING: brain runs at {brain_ratio:.2f}x real time - the fly will react with a lag. "
                  "Lower the game's graphics settings to give the brain more GPU.")
    else:
        game_speed = args.slowmo or float(np.clip(brain_ratio * 0.8, 0.1, 1.0))
        bng.control.queue_lua_command(f"simTimeAuthority.set({game_speed})")
    print(f"[main] brain runs at {brain_ratio:.2f}x real time -> game speed {game_speed:.2f}")
    bng.ui.display_message(f"Fruit fly brain in control ({fly.b.n} neurons)")
    viz = None if args.no_viz else BrainViz(fly.b, fly.inp, fly.out)
    loop_ms = TICK_MS / max(brain_ratio, 1e-3)

    t_start = time.time()
    last = time.time()
    step = 0
    da = 0.0
    off_since = None
    try:
        while True:
            now = time.time()
            dt_wall = now - last; last = now
            dt = dt_wall * game_speed
            world.dt_wall = dt_wall
            s = world.snapshot(dt)
            s["dopamine"] = da
            fly.sense(s)
            fly.think()
            steer, thr, brk = fly.act(s, dt_wall)
            world.last_throttle = thr
            s["reversing"] = fly.reverse
            s["steer"] = 0.0 if fly.reverse else steer
            car.control(steering=steer, throttle=thr, brake=brk, parkingbrake=0)

            reward, rpe = dop.step(s, max(dt, 0.01))
            if viz is not None and step % 2 == 0:
                ins = {k: float(fly.b.rate_hz[v].mean()) for k, v in fly.inp.items()}
                try:
                    view = roads.view(*s["view_pose"])
                    view["cars"] = s["view_cars"]
                except Exception:
                    view = None
                viz.send(ins, fly.rates, {**ins, **fly.rates}, (steer, thr, brk), fly.reverse,
                         s["speed"] * KMH, reward, dop.total, dop.events, view)
            da = reward / 5.0                         # felt next tick by PAM / PPL1 neurons
            fly.reinforce(rpe)

            for e in dop.events:
                print(f"  [dopamine] {e}")
                bng.ui.display_message(f"Fly: {e}")

            # resets
            # only reset when the car physically can't drive any more (a crash alone is not enough)
            # anti-stuck ladder: 3 s no progress -> fly is pushed to reverse (World.snapshot);
            # 7 s -> back on the road. Waiting (red light / car ahead) is capped at 25 s, and
            # wandering off-road for 6 s without heading back also resets.
            waiting = s["waiting"]
            world.immobile_t = world.immobile_t + dt_wall if (s["progress"] < 2.0 and not waiting) else 0.0
            world.wait_t = world.wait_t + dt_wall if (waiting and s["progress"] < 2.0) else 0.0
            world.lost_t = world.lost_t + dt_wall if (s["off_road"] and not s["returning"]) else 0.0
            world.flip_t = world.flip_t + dt_wall if s["upside_down"] else 0.0
            world.dead_t = world.dead_t + dt_wall if not s["engine_running"] else 0.0
            why = ("rolled over" if world.flip_t > 3 else "engine dead" if world.dead_t > 4 else
                   "stuck" if world.immobile_t > 7 else "waited too long" if world.wait_t > 25 else
                   "lost off-road" if world.lost_t > 6 else None)
            if why:
                print(f"  [reset] {why} -> car reset")
                bng.ui.display_message(f"Fly: reset ({why})")
                # put the car back ON THE ROAD (nearest road, right lane, facing along it)
                # ... and away from other cars, so it doesn't land back in the same jam
                rp, rq = roads.clear_road_pose(s["pos"], car.state["dir"], world.cars_abs)
                car.teleport(rp, rq, reset=True)
                dop.total -= 5
                world.stuck_t = world.off_t = world.push_t = 0
                world.immobile_t = world.flip_t = world.dead_t = 0; world.trail.clear()
                world.noprog_t = world.wait_t = world.lost_t = 0; world.off_rate = 0
                fly.reverse = False
                time.sleep(0.5)
                car.sensors.poll(); dop.last_damage = car.sensors["damage"].data.get("damage", 0.0)
                last = time.time()

            # keep the brain in step with the game: adapt game speed to loop speed
            loop_ms = 0.9 * loop_ms + 0.1 * dt_wall * 1000
            if not args.slowmo and not args.beammp and step % 20 == 19:
                target = float(np.clip(0.9 * TICK_MS / loop_ms, 0.1, 1.0))
                if abs(target - game_speed) > 0.03:
                    game_speed = target
                    bng.control.queue_lua_command(f"simTimeAuthority.set({game_speed})")

            if step % 20 == 0:
                r = fly.rates
                print(f"t={now - t_start:6.0f}s v={s['speed'] * KMH:5.1f}km/h lim={s['speed_limit'] * KMH:3.0f} "
                      f"steer={steer:+.2f} thr={thr:.2f} brk={brk:.2f} | DNa L/R {r['turn_L']:4.0f}/{r['turn_R']:4.0f} "
                      f"P9 {r['walk']:4.0f} MDN {r['back']:4.0f} GF {r['escape']:3.0f} | "
                      f"stop={s['stop_urgency']:.1f} off={int(s['off_road'])} wrong={int(s['wrong_side'])} "
                      f"rev={int(fly.reverse)} near={min(s['nearest_car'], 99):4.1f} spd={game_speed:.2f} "
                      f"| dopamine total {dop.total:+8.1f}")
            if step % 600 == 0 and step:
                fly.save()
            if args.server and step % 100 == 50:
                st = bng.control.queue_lua_command("return tostring(MPCoreNetwork.isMPSession())", response=True)
                # BeamMP often reconnects by itself (e.g. after a launcher hiccup) - only give up
                # if it is still out of the session after ~90 s
                if st != "true":
                    off_since = off_since or time.time()
                    print(f"  [beammp] not in the server session ({time.time() - off_since:.0f}s) - waiting for BeamMP to rejoin")
                    if time.time() - off_since > 90:
                        raise RuntimeError("disconnected from the BeamMP server")
                else:
                    off_since = None
            step += 1
            if args.minutes and now - t_start > args.minutes * 60:
                break
    except KeyboardInterrupt:
        pass
    finally:
        fly.save()
        if viz is not None:
            viz.close()
        for obj in (bng, car):                    # never hang on a dead connection while cleaning up
            try:
                obj.connection.skt.skt.settimeout(5)
            except Exception:
                pass
        try:
            car.control(steering=0, throttle=0, brake=1, parkingbrake=1)
            lim, en = (old_fps or "nil,nil").split(",")
            if lim != "nil":
                bng.control.queue_lua_command(f"settings.setValue('fpsLimit', {lim}); "
                                              f"settings.setValue('fpsLimitEnabled', {en})")
            if not args.beammp:
                bng.control.queue_lua_command("simTimeAuthority.set(1)")
            elif not args.keep_car:
                bng.vehicles.despawn(car)
        except Exception:
            pass
        print(f"[main] done. total dopamine {dop.total:+.1f}. learned synapses saved.")
        try:
            bng.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
