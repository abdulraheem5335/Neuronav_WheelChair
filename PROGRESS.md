# NeuroNav: what we have done so far

Last updated: 17 December 2026. This is the full record of the project: what was built, what was measured,
what we decided, and what is still open. Read this first when you come back to the project.

## 1. The project in short

A wheelchair that a person steers by imagining movements. The brain signal chooses the direction, the camera
checks that the direction is possible, and the chair moves only when it is sure enough. Everything runs in a
simulation with real, recorded brain signals. There is no headset and no real chair yet.

| The person imagines | The chair does |
|---|---|
| Feet | Go, or go straight |
| Left hand | Turn left |
| Right hand | Turn right |
| Tongue | Stop |
| Nothing | No new command |

## 2. Run it

```bash
cd ~/projects/EEG/eeg_signal_visualization/mvp/gazebo
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install        # once, and after adding files
source install/setup.bash
ros2 launch neuronav_wheelchair wheelchair.launch.py
```

This opens Gazebo and the website at http://127.0.0.1:3100/live. Close it with Ctrl+C before starting another one.

| Add to the launch command | Effect |
|---|---|
| `subject:=A02` | Another person, A01 to A09 |
| `route:=2` | Another route (some numbers do not fit on the floor plan and give an error) |
| `paths:=doors` | The old vision rule, where a door counts as a path |
| `doors:=open` | The easier hospital, as before 17 December |
| `model:=TCFormer` | One model alone instead of all six |
| `model:=mvp` | The first MVP decoder (left, right, rest) on a continuous signal |
| `headless:=true` | No window, ends by itself when the route is done |

Website only: `cd web && npm run start`. After changing it: `npm run build`.

## 3. How a brain signal becomes a command

1. About 4 m before a junction (or while parked) the chair asks the user.
2. The program plays a 4.5 second recording of that person for the movement the route needs. The recording is
   picked at random from day 2, runs 2 to 6.
3. The signal is scaled with the values of day 1. CSP + LDA uses the 8 to 30 Hz band instead.
4. Six models vote: CSP + LDA, EEGNet, ShallowConvNet, EEG-TCNet, ATCNet, TCFormer. The votes are averaged.
5. A rest check estimates whether the person imagined anything at all.
6. Context and the camera are added. A direction without a visible path becomes unlikely.
7. At 70 % or more the command is given. Below that, the chair asks again and adds up the answers.
8. The chair drives to the next junction by itself, on a known map. The laser stops it before obstacles, and it
   stops when a signal is lost.

Day 2, run 1 is used only to adjust the models to the person's signals of that day.

## 4. What we did

| Step | Result | Where |
|---|---|---|
| Robotic arm project: data checks, cleaning, training, uncertainty | Finished, then replaced by the wheelchair | `arm_training/`, outer repo |
| Paper replication on Kaggle, five deep models | TCFormer 84.6 % against 84.8 % in the paper | `arm_training/notebooks/05...` |
| Decision for the wheelchair (16 December 2026) | The arm hardware is dropped, its trained models are reused | |
| Decoder comparison on Kaggle, 3 commands | TCFormer with live adaptation is best, 94.6 % of junctions | `outputs/decoder_comparison/` |
| Wheelchair simulation in Gazebo and ROS 2 | Hospital, chair, laser, camera, real decoding while driving | `gazebo/` |
| Four commands with all six arm models | The chair asks, the user answers | `arm_models/` |
| Command log | Every command with votes, certainty and reason | Website, page Live |
| Website in Next.js, replaces Streamlit | Home, Technology, Results, Live | `web/` |
| Cleaning and training pipeline copied into the MVP | 14 tests pass | `arm_training/` |
| Path finder: real gaps instead of doors (17 December) | See section 6 | `gazebo/.../path_finder.py` |
| Software requirements document, draft | Still describes the 3 command version | `docs/NeuroNav_SRS_v0.1.docx` |

The first MVP (`neuronav/`, `scripts/`, `app.py`) was written by our teammate. We import it and do not change it.

## 5. Results: brain signals

**Paper replication.** BCI Competition IV 2a, trained on day 1, tested on day 2, mean of 9 people, 4 movements:

| Model | Ours | Published | Seeds |
|---|---|---|---|
| EEGNet | 67.7 % | 68.7 % | 1 |
| ShallowConvNet | 65.0 % | 67.5 % | 1 |
| EEG-TCNet | 62.5 % | 65.4 % | 1 |
| ATCNet | 76.6 % | 81.1 % | 3 |
| TCFormer | 84.6 % | 84.8 % | 5 |

**Wheelchair commands.** Offline test at the 70 % limit, mean of 9 people, day 2, runs 2 to 6:

| | All six models | TCFormer alone |
|---|---|---|
| One answer, 4 movements | 84.8 % | 85.2 % |
| Right command | 96.4 % | 95.1 % |
| Wrong command | 0.3 % | 2.9 % |
| No decision | 3.3 % | 1.9 % |
| Questions needed | 2.5 | 1.8 |
| A command although the user rests | 3.3 % | 14.6 % |

All six together are not more accurate per answer, but they make far fewer wrong commands.

**First MVP benchmark**, 3 commands, 2-D simulation: 83.8 % of junctions right. Switching the camera information
off gave almost the same number. This has not been measured for the 4 command version.

## 6. Results: finding the path

The old rule marked every door that touches the floor as a path. The new rule uses the depth camera to find a gap
in the wall that is wide enough, and SegFormer to check for floor in it.

Test on 144 pictures from three routes that were not used to build the rule, with closed doors and corridors
without doors:

| | Old rule | New rule |
|---|---|---|
| Side paths found, 2.5 to 5 m before the junction | 33 of 112 | 109 of 112 |
| Side paths found, 6 to 7 m | 0 of 56 | 6 of 56 |
| Path reported where there is none | 5 of 64 | 0 of 64 |

Picture: `outputs/path_finder/new_rule_top_old_rule_bottom.png` (new rule in the top two rows, old rule below).

## 7. Results: driving in the simulation

All drives use SegFormer. Each row is one drive unless stated.

| Person, route | Mode | Hospital and rule | Right junctions | Time |
|---|---|---|---|---|
| A03, 0 | Six models, chair asks | Easy, old rule | 6 of 6 (several drives) | 156 s |
| A02, 2 | Six models, chair asks | Easy, old rule | Waited at a junction without a decision, stopped by us | |
| A03, 0 | Six models, chair asks | Hard, old rule | Stuck: the corridor without a door was never seen | |
| A03, 0 | Six models, chair asks | Hard, new rule | 6 of 6 (two drives) | 158 s |
| A03, 0 | First MVP, continuous | Easy, old rule | 4 of 6 (two drives) | 126 s |
| A03, 0 | First MVP, continuous | Hard, old rule | 3 of 6 | 133 s |
| A03, 0 | First MVP, continuous | Hard, new rule | 4 of 6 | 129 s |

**Collisions:** none in the five drives where we compared the chair's true position with every wall and person.
The closest distance was 0.27 m, to the standing person.

**Continuous or asking first?** In continuous mode the same two junctions go wrong even with the new path finder,
so the cause is mainly the brain signal. Asking first stays the main mode.

**Signal loss:** when the brain signal was frozen during a drive, the chair stopped within about 1.4 m and went on
when it came back.

## 8. What to say honestly

* The brain signals are real recordings, not a live headset. The program plays the movement that the planned route
  needs. The models do not know the answer.
* The recordings are picked at random and mistakes stay in the log. But A03 is the best of the 9 people (93 % per
  answer). A02, the weakest, reaches 74 %. Show both.
* The 70 % limit was chosen on the same day 2 recordings, so the 96.4 % is slightly optimistic.
* There are only a few full drives, with two people and two routes.
* One "stop" per route is planned at the second junction, to show that stop and go work.
* The chair knows its exact position from the simulator. A real chair would need localisation.
* In corridors the chair does not ask, so the user cannot stop it there by imagining the tongue.

## 9. Decisions

* The wheelchair is the project. No more arm work.
* Training runs in notebooks on Kaggle. Papers are followed strictly.
* The chair asks first, because the models only work when the timing is known. If the window ends half a second
  early, TCFormer drops from 85 % to 47 %.
* All work goes into `mvp/`. The teammate's package `neuronav/` stays unchanged.
* The website uses a light, clinical look with little text.

## 10. Still open

Next, in this order:

1. Drive all 9 people on 3 routes with a randomly placed stop (27 drives, about 2 hours). This gives a fair result.
2. Put `mvp/` in its own private GitHub repository, with a list of dependencies. Nothing in `mvp/` is in Git yet, and
   the outer repository ignores it. **Make a backup until then.**
3. Update the requirements document to 4 commands, then write the design document and the test document.

Later:

* Let the user stop the chair in corridors too, and add an emergency stop button.
* Retrain on Kaggle with shifted timing and rest examples, so the user can give a command at any moment.
* Connect TCFormer with live adaptation to the simulation.
* Measure how much the camera helps the 4 command version.
* Check for obstacles while the chair turns on the spot. The laser does not see behind the chair.
* Test glass doors, half open doors and crowded corridors.
* Set up the Jira project. Add Team and Contact pages (names, roles and photos are needed).
* Expire the old Kaggle tokens.

State of the outer repository: 8 commits are not pushed, and some changes are not committed (README, plan, Kaggle
script, the move of `ros2_ws` to `mvp/`).

## 11. Where everything is

| Path | Content |
|---|---|
| `README.md` | Setup, the first MVP, list of files |
| `arm_models/` | The six models in use: loading, voting, command rules, offline test |
| `arm_training/` | How they were made: data, cleaning, training, Kaggle jobs, results |
| `gazebo/` | The wheelchair simulation, with its own README |
| `web/` | The website, with its own README |
| `neuronav/`, `scripts/`, `app.py` | The first MVP by our teammate |
| `outputs/gazebo/` | One file per simulated drive. `live/` is overwritten by every run |
| `outputs/arm_models/` | Weights and the offline test |
| `outputs/path_finder/` | Scores and picture of the path finder test |
| `outputs/decoder_comparison/` | Kaggle comparison of EEGNet and TCFormer |
| `docs/` | Requirements document |
| `data/` | EEG recordings (not for GitHub), vision model, corridor videos |

Compare the path rules again: `gazebo/src/neuronav_wheelchair/neuronav_wheelchair/path_benchmark.py` (its first lines
explain how).
