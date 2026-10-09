"""
Always-on fly: keeps the fly driving on your BeamMP server, in its own copy of the game, forever.

    python fly_server.py                       # server YOUR_SERVER_IP:30814
    python fly_server.py --server 1.2.3.4:30814

- The fly's game is separate from yours (own folder, own BeamMP launcher logged in as guest, low
  graphics, small muted window), so you can open your normal BeamMP and join the server any time.
- If the fly's game crashes, freezes or gets disconnected, it is closed and started again.
- What the fly learns is saved continuously (data/learned_synapses.pt).
Stop with Ctrl+C (this also closes the fly's game).
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "data", "fly_server.log")
STALL_S = 300            # restart the fly if it prints nothing for this long


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kill_fly_game():
    """Close ONLY the fly's game copy and launcher (identified by their folders), never yours."""
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'BeamNG*' -or $_.Name -like 'BeamMP*') -and ("
        "($_.CommandLine -like '*fly_userfolder*') -or ($_.ExecutablePath -like '*FlyBrain-BeamNG*fly_launcher*')) "
        "} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $_.Name }"
    )
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    names = [n for n in out.split() if n]
    if names:
        log(f"closed the fly's game: {', '.join(names)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="YOUR_SERVER_IP:30814")
    ap.add_argument("--car", default="etk800")
    ap.add_argument("--traffic", type=int, default=8, help="AI traffic cars on the server (0 = none)")
    ap.add_argument("--no-viz", action="store_true", help="don't open the live brain window")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    # only one always-on fly at a time (e.g. started at login AND by hand)
    import socket
    lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        lock.bind(("127.0.0.1", 47123))
    except OSError:
        print("the always-on fly is already running - nothing to do")
        return
    log(f"always-on fly starting, server {args.server}")
    failures = 0
    try:
        while True:
            cmd = [sys.executable, "-u", "-W", "ignore", os.path.join(HERE, "drive.py"),
                   "--server", args.server, "--solo", "--fly-instance", "--car", args.car,
                   "--traffic", str(args.traffic)]
            if args.no_viz:
                cmd.append("--no-viz")
            t0 = time.time()
            log("starting the fly's game and joining the server...")
            drive_log = os.path.join(HERE, "data", "fly_drive.log")
            with open(drive_log, "a", encoding="utf-8") as out:
                proc = subprocess.Popen(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT)
                # watchdog: the driver prints all the time while it drives; if its log goes quiet
                # for STALL_S seconds it is frozen (e.g. a dead game connection) -> kill and restart
                while proc.poll() is None:
                    time.sleep(15)
                    quiet = time.time() - os.path.getmtime(drive_log)
                    if quiet > STALL_S:
                        log(f"the fly froze (no output for {quiet / 60:.0f} min) - restarting it")
                        proc.kill()
                        break
                code = proc.wait()
            ran = time.time() - t0
            log(f"fly session ended after {ran / 60:.1f} min (exit code {code}); restarting")
            kill_fly_game()
            failures = failures + 1 if ran < 120 else 0
            # back off if it keeps failing quickly (server down, game update, ...)
            wait = min(300, 10 * 2 ** min(failures, 5)) if failures else 10
            log(f"waiting {wait}s before restarting")
            time.sleep(wait)
    except KeyboardInterrupt:
        log("stopping (Ctrl+C)")
        kill_fly_game()


if __name__ == "__main__":
    main()
