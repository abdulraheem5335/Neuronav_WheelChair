# NeuroNav MVP

The camera finds the paths, the brain picks one, and the speed follows confidence.
A working prototype of a brain-controlled wheelchair's junction decisions. It runs on **real EEG**
(public datasets), a **real vision model** on **real hospital-corridor video**, and **simulated chair motion**.

**[PROGRESS.md](PROGRESS.md)** is the full record: what was done, all results, decisions and open work.

Read **[EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md)** for what to show, the results, and what is real versus simulated.

## Run it

All commands are run from this folder in PowerShell. Everything is installed in `.venv` only; the global Python is not changed.

Website (the main thing to show; needs Node.js 20.9 or newer). Once:
```bash
cd web && npm install && npm run build
```
Then `npm run start` and open http://127.0.0.1:3100. The Gazebo launch starts it by itself. See [web/README.md](web/README.md).

The earlier Streamlit dashboard still works:
```powershell
.venv\Scripts\python -m streamlit run app.py
```

Live verification (about 1 minute, 8 checks). It re-runs the decoder, vision and fusion on the real data and checks that they give exactly what the demo video shows; figures go to `outputs/verify/`:
```powershell
.venv\Scripts\python verify_live.py
```

Re-render the demo video live (about 1–2 minutes; writes `outputs/demo/live_render_A03_seed0.mp4`, so the original is kept):
```powershell
.venv\Scripts\python scripts\render_demo.py --subject 3 --seed 0
```

In Cursor or VS Code, open this folder: the Run and Debug panel has these as buttons (1 verify, 2 dashboard on port 8502, 3–4 re-render), and `verify_live.py` can be run cell by cell with "Run Cell".

Full pipeline from scratch, in order:
```powershell
.venv\Scripts\python -I scripts\download_data.py bnci video
```
```powershell
.venv\Scripts\python scripts\train_bnci.py
```
```powershell
.venv\Scripts\python scripts\process_videos.py
```
```powershell
.venv\Scripts\python scripts\benchmark.py
```
```powershell
.venv\Scripts\python scripts\analysis.py
```
```powershell
.venv\Scripts\python scripts\demo_stats.py
```
Optional, the 109-person dataset:
```powershell
.venv\Scripts\python -I scripts\download_data.py eegmmidb
```
```powershell
.venv\Scripts\python scripts\train_mmidb.py
```
```powershell
.venv\Scripts\python scripts\benchmark.py --glob "S*" --tag mmidb --routes 20 --grid_routes 12
```

## Gazebo simulation (Linux / WSL2)

The decision layer also drives a simulated wheelchair through a simulated hospital in Gazebo + ROS 2,
closed-loop: real EEG decoded live, SegFormer on the chair's camera, the fusion above, and a chair
that really drives, turns and enters dead ends. See **[gazebo/README.md](gazebo/README.md)**.

```bash
cd gazebo && source /opt/ros/lyrical/setup.bash && colcon build --symlink-install && source install/setup.bash
ros2 launch neuronav_wheelchair wheelchair.launch.py vision:=segformer
```

## Files

| Path | What it is |
|---|---|
| `neuronav/eeg.py` | Loading BCI IV-2a and EEGMMIDB, causal band-pass filter, 2 s windows, Euclidean alignment |
| `neuronav/decoder.py` | EEGNet, training, temperature scaling, conformal prediction, ECE and reliability |
| `neuronav/vision.py` | SegFormer-B0 segmentation, branch, opening and obstacle rules, per-video caching |
| `neuronav/fusion.py` | **Our contribution**: change-point Bayesian fusion and confidence-paced speed |
| `neuronav/sim.py` | Routes, virtual users replaying real decoder outputs, the 4 methods and 4 ablations |
| `neuronav/demo.py` | The demo video renderer (live decoding of raw EEG, overlays, panels) |
| `web/` | Website (Next.js): home, technology, results, live run with command log |
| `app.py` | Earlier Streamlit dashboard |
| `arm_models/` | The six models trained for the robotic arm, used as prompted wheelchair commands, and their offline test |
| `arm_training/` | How those six models were made: data loading, cleaning, training notebooks, Kaggle jobs and results, see [its README](arm_training/README.md) |
| `outputs/arm_models/` | Their weights, day-2 results and the offline test |
| `scripts/` | Download, training, benchmark, figures, demo statistics |
| `outputs/decoders/<user>/` | Trained model, calibration, alignment matrix, replay streams per user |
| `outputs/benchmark/` | All benchmark tables (CSV) |
| `outputs/figures/` | Figures for the report or paper |
| `outputs/demo/` | Demo videos and their per-scene logs |
| `gazebo/` | ROS 2 + Gazebo wheelchair simulation (package `neuronav_wheelchair`), see its README |
| `outputs/gazebo/` | One JSON per simulated run |
| `outputs/path_finder/` | Comparison of the old path rule (doors) and the new one (gaps in the wall) |
| `outputs/decoder_comparison/` | Results of the Kaggle decoder comparison |
| `ros2_ws/` | Earlier ROS 2 + Gazebo simulation of the robotic arm (package `neuronav_sim`) |
| `notebooks/` | Kaggle notebook comparing decoders (EEGNet, TCFormer, each with live adaptation) on the route benchmark |
| `docs/NeuroNav_SRS_v0.1.docx` | Software Requirements Specification (draft) |

## Data and licences
* BCI Competition IV-2a (BNCI Horizon 2020, `001-2014`): free for research.
* PhysioNet EEG Motor Movement/Imagery Database: ODC-By 1.0.
* Corridor clips: Pexels videos 5203511, 5203510, 36718656 (Pexels licence, free to use).
* SegFormer-B0 ADE20K weights: `nvidia/segformer-b0-finetuned-ade-512-512` (NVIDIA research licence, non-commercial).
