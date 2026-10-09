"""Watch the fly's car for a minute and count how often ESC / traction control / ABS intervene."""
import time
from beamngpy import BeamNGpy
from beamngpy.sensors import Electrics
bng = BeamNGpy("localhost", 25253); bng.open(launch=False)
name = bng.control.queue_lua_command(
    "local o = scenetree.findObject('flybrain') return o and o:getName() or ''", response=True)
car = bng.vehicles.get_current()[name]
car.connect(bng)
print("ESC mode:", car.get_esc_mode())
car.sensors.attach("el_probe", Electrics())
keys = {"esc_active": 0, "isYCBrakeActive": 0, "isTCBrakeActive": 0, "abs_active": 0, "isABSBrakeActive": 0}
n = moving = 0
for _ in range(240):                      # ~60 s at 4 Hz
    car.sensors.poll("el_probe")
    e = car.sensors["el_probe"].data
    n += 1
    moving += (e.get("wheelspeed", 0) or 0) > 3
    for k in keys:
        keys[k] += bool(e.get(k))
    time.sleep(0.25)
print(f"{n} samples, moving in {moving}")
for k, v in keys.items():
    print(f"  {k:18s} active {100 * v / n:5.1f}% of the time")
car.sensors.detach("el_probe")
bng.disconnect()
