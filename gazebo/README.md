# NeuroNav in Gazebo: the wheelchair, closed-loop

The MVP's decision layer drives a simulated power wheelchair through a simulated hospital, using
the MVP's own code unchanged (`neuronav/fusion.py`, `vision.py`, `demo.py`, `eeg.py`, `sim.py`)
and its trained decoders. It adds what the 2-D benchmark and the corridor video cannot have:
the chair actually moves, so distance, speed, turning, wrong branches and obstacles are physical.

```
real EEG (day 2) ──▶ user's EEGNet, every 0.25 s ──▶ p(left, right, rest)
                                                          │
chair camera + depth ──▶ SegFormer-B0 + path finder ──▶ p(L, S, R), obstacle
                                                          ▼
                                     MVP fusion + confidence-paced speed
                                                          ▼
                     drive along the corridor, turn on the spot, laser safety stop
```

## Four commands, all arm models (default, `model:=all`)

| The user imagines | Parked | Junction ahead |
|---|---|---|
| feet | GO | GO STRAIGHT |
| left / right hand | | TURN LEFT / TURN RIGHT |
| tongue | | STOP |
| nothing | stays parked | slows down, waits 0.6 m before the junction, never guesses |

The six models trained for the robotic arm (CSP+LDA, EEGNet, ShallowConvNet, EEG-TCNet, ATCNet, TCFormer) vote
together. They only work on windows cut exactly as in training, so the chair **prompts** the user and reads the
4 s after the prompt. Prompts are added up until one command is at least 70 % sure. Each prompt gives one line in the
command log: issued or withheld, and why. A command is valid until the next junction; tongue is a normal command,
not the safety stop (that is the laser, and the stop when a signal is lost).

Offline test (`python -m arm_models.evaluate` in `mvp/`; nine people, day 2, runs 2 to 6; run 1 is the daily calibration;
camera values drawn at random). All thresholds from 60 to 95 % are in `outputs/arm_models/evaluation.json`; 70 % was picked
from that same table:

| At 70 % | 4-class accuracy, one prompt | Right command | Wrong command | No decision in 8 prompts | Prompts needed | Command although nothing was imagined |
|---|---|---|---|---|---|---|
| TCFormer alone | 85.2 % | 95.1 % | 2.9 % | 1.9 % | 1.8 | 14.6 % |
| All six | 84.8 % | 96.4 % | 0.3 % | 3.3 % | 2.5 | 3.3 % |

Limits: about 12 s per decision. One prompt separates "nothing" from imagery only moderately (AUC 0.77). The pauses used as
"nothing" had no cue before them, so a real user who ignores a prompt may look different.

## Website

The launch also starts the website (http://127.0.0.1:3100/live; build it once, see `web/README.md`): floor plan with the chair,
SegFormer picture, EEG with each model's vote, and the command log. Finished runs can be replayed there. `dashboard:=false`
turns it off.

## Requirements

**Linux** (Ubuntu 26.04 tested; on Windows use WSL2 with Ubuntu) with:
* ROS 2 Lyrical and Gazebo Sim 10 (Jetty): `ros-lyrical-desktop`, `ros-lyrical-ros-gz`
* a Linux Python 3 environment with `torch`, `transformers`, `opencv-python-headless`, `scipy`,
  `numpy`, `scikit-learn`, `einops` and `braindecode` 2.1.0 (ATCNet; works without
  `torchaudio`) for the live EEG and vision nodes (the MVP's Windows `.venv` cannot be used here).
  It is found from `python:=...`, then `$NEURONAV_PYTHON`, then `mvp/.venv/bin/python`.
  Without it, run with `eeg:=replay vision:=script` (no torch needed).
* the MVP's data and outputs: `data/eeg/bnci2014_001/`, `data/models/` (SegFormer weights),
  `outputs/decoders/A01..A09/` (from `scripts/train_bnci.py`).

## Build (once)

```bash
cd mvp/gazebo
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
```

## Run

Every new terminal: `source /opt/ros/lyrical/setup.bash && source mvp/gazebo/install/setup.bash`

```bash
ros2 launch neuronav_wheelchair wheelchair.launch.py                       # A03, all arm models, SegFormer, website
ros2 launch neuronav_wheelchair wheelchair.launch.py model:=TCFormer subject:=A07 route:=3
ros2 launch neuronav_wheelchair wheelchair.launch.py model:=mvp vision:=script method:=stop_decide   # the MVP's own decoder
ros2 launch neuronav_wheelchair wheelchair.launch.py headless:=true        # no window, exits when done
```

Watch it (second terminal):

```bash
ros2 run rqt_image_view rqt_image_view /wheelchair/eeg_view            # EEG, decoder, decision
ros2 run rqt_image_view rqt_image_view /wheelchair/vision/overlay      # what SegFormer sees 
ros2 topic echo /wheelchair/command_log                                # every prompt and command
ros2 topic echo /wheelchair/status                                     # everything as JSON, 4 Hz
```

In the Gazebo window: right-click `wheelchair` in the entity list, then **Follow**.

| Argument | Values | Default |
|---|---|---|
| `subject` | A01 … A09 | A03 |
| `model` | `all`, one of `CSP+LDA` `EEGNet` `ShallowConvNet` `EEGTCNet` `ATCNet` `TCFormer`, or `mvp` (3-class EEGNet) | `all` |
| `dashboard` | start the website with the simulation | `true` |
| `method` (with `model:=mvp`) | `ours`, `ours_nopace`, `ours_novision`, `ours_raw`, `stop_decide`, `vanacker` | `ours` |
| `route` | benchmark route number (= `make_route(default_rng(1000 + r))`); 5 and 49 do not fit the grid | 0 |
| `eeg` (with `model:=mvp`) | `live`: real EEG through the user's decoder · `replay`: the exported streams (identical to the 2-D benchmark) | `live` |
| `vision` | `script`: the benchmark's vision values · `segformer`: SegFormer on the chair camera | `segformer` |
| `paths` | `depth`: a path is a real gap in the wall with floor in it · `doors`: the MVP's rule, a door is a path | `depth` |
| `doors` | `mixed`: closed room doors, side corridors with and without a doorway · `open`: an open doorway at every side corridor | `mixed` |
| `obstacles` | parked trolleys and standing staff against the walls | `true` |
| `headless` | no GUI; shuts down when the route is finished | `false` |

**No signal, no movement:** the chair stops if the decoder output is missing for 1 s, or the laser or position
for 0.5 s, and continues when it returns (`signal_stops` in the run log). With `model:=mvp`, *rest* means
"keep going straight", so there the chair does drive forward while the user imagines nothing.

Results: one JSON per run in `outputs/gazebo/` (per junction: correct, choice, time, stops,
metres decided before the junction, clearance, vision at commit; plus a 4 Hz trace of the run).

If a launch says *"Another world of the same name is running"*, a Gazebo server from an earlier
run is still alive: `pkill -f "[g]z-sim-main.*neuronav_ward"`.

## What is in the package

| File | What it does |
|---|---|
| `layout.py` | Lays a benchmark route out on a 2.4 m corridor grid (wanted branch continues, others are dead ends), walls, doors, ceiling, obstacles, SDF world |
| `textures.py` | Procedural floor, wall, ceiling and door textures |
| `model.py` | Mid-wheel-drive power chair: DiffDrive, pose, 270° laser, optional RGB-D camera |
| `make_world.py` | Writes world + chair + route files for one route |
| `eeg_live_node.py` | Plays the user's real day-2 EEG (rest, or a real imagery trial when they intend to turn) and decodes it live; EEG panel |
| `bci_replay_node.py` | `eeg:=replay`: the MVP's exported decoder outputs (VirtualUser) |
| `arm_eeg_node.py` | Plays a real trial of the intended movement per prompt; all arm models vote live |
| `arm_controller_node.py` | Prompts, four commands, command log; driving and safety from `controller_node.py` |
| `live_files.py` | The small files in `outputs/gazebo/live/` that the website reads |
| `vision_node.py` | SegFormer and the path finder on the chair camera; overlay with the paths and an obstacle box |
| `path_finder.py` | Finds paths as gaps in the wall: depth camera for the gap, SegFormer for the floor in it |
| `path_benchmark.py` | Compares the old and the new path rule on the same pictures with known answers |
| `controller_node.py` | MVP junction logic per method, fusion, speed, pure-pursuit driving, laser safety, metrics |
| `launch/wheelchair.launch.py` | Everything above, in order |

## Real versus simulated

| Real | Simulated |
|---|---|
| EEG recordings, the decoders (run live), SegFormer, the fusion and speed code | The chair and the building (Gazebo physics and rendering) |
| | When the user starts imagining (0.75 s after the junction is within 8 m) |
| | Localisation: the chair's pose comes from the simulator (as from AMCL/SLAM on a known map) |
| | `vision:=script` uses the benchmark's vision numbers; `vision:=segformer` uses rendered images |

## First findings

* With **live SegFormer**, side doorways are detected only about 2–4 m before a junction (the
  benchmark assumed vision from 8 m). Turns are then decided later (about 1.2 m instead of
  4–6 m before the junction), and a late-seen turn can lose to "straight". (Old rule; see the next point.)
* **Doors are not paths.** The MVP's rule marks a door that touches the floor as a path. `paths:=depth` looks for a
  real gap instead. Test on 144 pictures of three routes that were not used to build the rule (6, 7, 8, `doors:=mixed`):

  | | Old rule (`doors`) | New rule (`depth`) |
  |---|---|---|
  | Side paths found, 1.5 to 2 m before the junction | 21 of 56 | 52 of 56 |
  | Side paths found, 2.5 to 3 m | 28 of 56 | 56 of 56 |
  | Side paths found, 4 to 5 m | 5 of 56 | 53 of 56 |
  | Side paths found, 6 to 7 m | 0 of 56 | 6 of 56 |
  | Path reported where there is none | 5 of 64 | 0 of 64 |

  Driving route 0 with A03 and all arm models: the old rule got stuck at junction 1 (a corridor without a door),
  the new rule made 6 of 6. With the continuous decoder (`model:=mvp`): old 3 of 6, new 4 of 6. One drive each.
  The depth picture has added noise (2 % at 4 m) and is used up to 8 m. Not covered: glass doors, half open doors,
  crowded corridors, real buildings. Scores: `outputs/path_finder/`.
* A wrong choice costs real time: the chair enters the dead end, turns round and comes back.
