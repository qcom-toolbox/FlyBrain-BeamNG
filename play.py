"""
Play with the fly: opens YOUR BeamMP (your normal game, settings and login), joins the fly's server,
spawns your default car and puts you on the road right behind the fly's yellow car.

    python play.py                       # server YOUR_SERVER_IP:30814
    python play.py --server 1.2.3.4:30814
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

from beamngpy import BeamNGpy

HOME = r"C:\Program Files (x86)\Steam\steamapps\common\BeamNG.drive"
LAUNCHER = os.path.expandvars(r"%APPDATA%\BeamMP-Launcher\BeamMP-Launcher.exe")
PORT = 25252        # control port for YOUR game (the fly's game uses 25253)

FIND_FLY_LUA = """
local best
for i = 0, be:getObjectCount() - 1 do
  local o = be:getObject(i)
  if o and not MPVehicleGE.isOwn(o:getId()) then
    local p, d = o:getPosition(), o:getDirectionVector()
    best = {p.x, p.y, p.z, d.x, d.y}
    if o:getJBeamFilename() == 'etk800' then break end
  end
end
return best and jsonEncode(best) or ''
"""


def connect(tries=1):
    for _ in range(tries):
        try:
            b = BeamNGpy("localhost", PORT, home=HOME)
            b.open(launch=False)
            return b
        except Exception:
            time.sleep(2)
    return None


def q(b, lua):
    return b.control.queue_lua_command(lua, response=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="YOUR_SERVER_IP:30814")
    args = ap.parse_args()
    host, _, port = args.server.partition(":")
    port = int(port or 30814)

    b = connect()
    if b is None:
        print("opening your BeamMP...")
        subprocess.Popen([LAUNCHER, "--", "-tcom", "-tport", str(PORT)], cwd=os.path.dirname(LAUNCHER),
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        b = connect(tries=120)
        if b is None:
            raise SystemExit("could not reach your game. If BeamMP was already open, close it and run this again.")

    for _ in range(90):
        if q(b, "return tostring(MPCoreNetwork ~= nil)") == "true":
            break
        time.sleep(2)
    if q(b, "return tostring(MPCoreNetwork.isLoggedIn())") != "true":
        print("logging in to BeamMP (your saved account, otherwise guest)...")
        b.control.queue_lua_command("MPCoreNetwork.autoLogin()")
        for _ in range(8):
            time.sleep(2)
            if q(b, "return tostring(MPCoreNetwork.isLoggedIn())") == "true":
                break
        else:
            b.control.queue_lua_command("MPCoreNetwork.login()")      # guest
            time.sleep(6)

    if q(b, "return tostring(MPCoreNetwork.isMPSession())") != "true":
        print(f"joining {host}:{port} ...")
        b.control.queue_lua_command(f"MPCoreNetwork.connectToServer('{host}', {port}, 'Fly Brain Training', true)")
        for _ in range(150):
            time.sleep(2)
            st = q(b, "return tostring(MPCoreNetwork.isMPSession()) .. ',' .. tostring(getMissionFilename())") or ""
            if st.startswith("true,") and st.split(",", 1)[1] not in ("", "nil"):
                break
        else:
            raise SystemExit("could not join the server - is the always-on fly / server running?")
    time.sleep(10)          # world + other players' cars

    # your car: spawn your default vehicle if you don't have one
    if q(b, "local v = be:getPlayerVehicle(0) return v and 'yes' or ''") != "yes":
        b.control.queue_lua_command("core_vehicles.spawnDefault()")
        time.sleep(6)

    fly = q(b, FIND_FLY_LUA)
    if fly:
        x, y, z, dx, dy = json.loads(fly)
        # 20 m behind the fly, facing the same way (the game's own safe teleport)
        b.control.queue_lua_command(
            f"local v = be:getPlayerVehicle(0) if v then spawn.safeTeleport(v, vec3({x - dx * 20}, {y - dy * 20}, {z + 0.5}), "
            f"quatFromDir(vec3({dx}, {dy}, 0)), nil, nil, nil, nil, true) end")
        print("you're on the road right behind the fly's yellow car (plate FLYBRAIN). Have fun!")
    else:
        print("you're on the server - the fly's car isn't visible yet (it may be resetting). "
              "Look for the yellow car with plate FLYBRAIN.")
    b.disconnect()          # leave the game running, just stop controlling it


if __name__ == "__main__":
    main()
