# Fruit-fly brain drives BeamNG.drive

A simulation of the **whole adult *Drosophila* brain** (FlyWire connectome v783: 138,639 neurons,
~15M connections, leaky integrate-and-fire model from Shiu et al. 2024) runs on the GPU and drives a
car in BeamNG.drive. It learns from **dopamine**.

## Setup

You need Windows with BeamNG.drive (Steam), Python 3.10+ and an NVIDIA GPU (the brain also runs on CPU, but too slowly to drive). For multiplayer, also install the BeamMP launcher.

```
git clone https://github.com/qcom-toolbox/FlyBrain-BeamNG
cd FlyBrain-BeamNG
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
Then download the fly brain data (~136 MB) with the commands in [Data download](#data-download).

## Run

```
python drive.py                  # launches BeamNG, spawns the car + 6 AI cars, opens the brain window
python drive.py --traffic 0      # empty roads
python drive.py --minutes 10     # stop after 10 minutes
python drive.py --no-learn       # innate connectome only, no dopamine learning
python drive.py --no-viz         # no brain window
python drive.py --map italy
python drive.py --beammp       # multiplayer, see below
```
Ctrl+C stops it; what the fly learned is saved to `data/learned_synapses.pt` and loaded next time
(delete that file to start a fresh fly).

## Drive with the fly on a BeamMP server (you + friends)

The fly gets **its own car** (yellow ETK 800, plate FLYBRAIN) on your server. You and your friends
drive your own cars around it; the fly sees your cars (it avoids them, and gets punished for
crashing into or crowding them). Everyone on the server sees the fly's car as your second car.

```
python drive.py --beammp
```
1. This starts BeamMP for you (with the control port the fly needs). If BeamMP is already open,
   close it first: it must be started by this script.
2. In the game: **Multiplayer → Direct Connect** to your server, then spawn your car.
3. The fly's car appears on the road ~25 m in front of you and starts driving.
4. Ctrl+C in the terminal: the fly's car is removed (`--keep-car` to leave it).

### Unattended training on your own server
```
python drive.py --server YOUR_SERVER_IP --solo          # joins by itself, no human needed
python drive.py --server YOUR_SERVER_IP                 # joins by itself, you spawn your car, fly drives next to you
```
`--server` joins automatically (BeamMP must be logged in, or set to guest, in its launcher).
`--solo` makes the fly's car the player car, so it can train for hours on an empty server.

### Install the server on a Linux box (Debian 12/13, Ubuntu 22.04/24.04)
`server/install_beammp_server.sh` downloads BeamMP-Server, writes the config (private, MaxCars = 3,
west_coast_usa) and installs it as a service that starts on boot:
```
scp server/install_beammp_server.sh user@YOUR_SERVER_IP:
ssh -t user@YOUR_SERVER_IP "bash install_beammp_server.sh YOUR_AUTHKEY"
```

### Server setup (private server, manual)
- Get the server: https://github.com/BeamMP/BeamMP-Server/releases (`BeamMP-Server.exe`), run it once
  to create `ServerConfig.toml`.
- In `ServerConfig.toml`:
  ```toml
  Private = true        # not listed publicly
  MaxCars = 2           # IMPORTANT: you + the fly's car (3+ if friends also want 2 cars)
  MaxPlayers = 8
  Map = "/levels/west_coast_usa/info.json"   # has roads + traffic lights the fly understands
  AuthKey = "..."       # from https://keymaster.beammp.com (log in with your BeamMP account)
  ```
- Friends connect with Direct Connect to your IP and port (default 30814). Over the internet either
  forward port 30814 (TCP + UDP) on your router, or all join the same Tailscale / ZeroTier /
  Radmin VPN network and use that IP.
- The brain runs on the PC of whoever starts `drive.py --beammp` (needs the NVIDIA GPU). On a server
  the game can't be slowed down, so if the brain can't keep up it reacts with a delay: lower the
  game's graphics settings if the console warns about it.

## How the fly sees and acts

| Game situation | Sensory neurons stimulated | What the connectome does |
|---|---|---|
| Road ahead bends left/right | LC10 (visual target tracking) on that side | turns toward it (DNa01/DNa02) |
| Close to a road edge | LC6 / LPLC1 on that side | turns away |
| Car approaching | LPLC2 (looming detector) | giant-fiber escape (DNp01) → brake, turns away |
| Red light / stop sign / bend too fast | LPC1 | backward walking (MDN) → brake |
| Stuck against something | LPC1 | MDN → **reverse gear** |
| Wants to go faster | LC31b, LC9 | forward walking (DNp09 / P9) → throttle |
| Dopamine reward / punishment | PAM / PPL1 dopamine neurons | + plasticity on motor-neuron inputs |

The input neurons were picked by `screen.py`, which stimulates every sensory/visual cell type and
records which motor neurons respond. The *mapping* from game to neurons is hand-designed; the
*decisions* come from spikes moving through the real wiring.

## Dopamine rules

| + reward | − punishment |
|---|---|
| on the road, aligned with it; more speed = more (up to 140 km/h) | crash: **−20 and car reset** |
| centred in its lane | small bump / scrape |
| waiting correctly at a red light / stop sign | leaving the road (−4, then continuous); reset after 10 s off-road |
| crossing an intersection legally (+2) | running a red light (−10), rolling a stop sign (−6) |
| reversing out of a stuck spot | not moving / crawling / wiggling in place: **grows the longer it lasts** |
| | above 140 km/h: grows steeply with speed |
| | too close to another car (any side), tailgating |
| | wrong side of the road / against a one-way |
| | harsh sideways g-forces, rolling over (−10, reset) |

Learning: three-factor rule. Synapses onto the motor neurons keep an eligibility trace
(pre spike × post activity, ~1 s). Reward-prediction error × eligibility changes their strength,
bounded to 0.5×–2× the real connectome weight.

## Files
- `brain.py`: GPU whole-brain LIF simulation plus dopamine plasticity
- `drive.py`: game interface, sensory encoding, motor decoding, dopamine rules, main loop
- `roads.py`: BeamNG AI road graph: lane, edges, bends, one-ways
- `viz.py`: live brain window
- `screen.py`: finds which sensory neurons drive which motor neurons
- `test_reflexes.py`: checks the innate reflexes offline

Requirements are in `requirements.txt`. `beamngpy==1.35.1` must match the game's protocol version; install the CUDA build of PyTorch for GPU speed.

## Data download
```
curl -L -o data/Completeness_783.csv https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Completeness_783.csv
curl -L -o data/Connectivity_783.parquet https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Connectivity_783.parquet
curl -L -o data/annotations.tsv https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
```

## Credits

The brain data is not included in this repo. The commands above download it from its original sources, and it stays under those sources' terms. If you use it, please cite:

- Dorkenwald et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature.
- Schlegel et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* Nature. ([flywire_annotations](https://github.com/flyconnectome/flywire_annotations))
- Shiu et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature. ([Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model))

BeamNG.drive is a game by BeamNG GmbH and BeamMP is a community multiplayer mod; neither is included or affiliated with this project. You need your own copy of the game.

## License

The code is under the [BSD 2-Clause License](LICENSE). The FlyWire data and BeamNG.drive are not covered by it.
