"""NeuroNav MVP: live verification (show this to the supervisor).

Proves that what the demo video shows is computed by real code on real data, by re-running each
part live and comparing it with the numbers the video recorded while it was being rendered
(outputs/demo/neuronav_demo_A03.json).

Run the whole file:      .venv\\Scripts\\python verify_live.py
Or cell by cell:         open it in Cursor / VS Code and click "Run Cell" above each  # %%  line
Figures are saved in outputs/verify/ (and shown inline when run cell by cell).
"""
# %% 0. Setup
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))
INTERACTIVE = "ipykernel" in sys.modules
import matplotlib  # noqa: E402
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from neuronav import BRANCHES  # noqa: E402
from neuronav.config import CFG, DATA, OUT  # noqa: E402

FIG = OUT / "verify"
FIG.mkdir(parents=True, exist_ok=True)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def show(fig, name):
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight")
    print(f"  figure saved: {FIG / name}")
    plt.show() if INTERACTIVE else plt.close(fig)


SUBJECT, SEED = 3, 0                       # the main demo video: user A03, seed 0
DEMO_LOG = json.loads((OUT / "demo" / "neuronav_demo_A03.json").read_text())
print("Demo video log loaded:", len(DEMO_LOG), "scenes,",
      sum(len(s["log"]) for s in DEMO_LOG), "recorded 0.25 s steps")

# %% 1. Real EEG: read the raw recording file
from neuronav.eeg import BNCI_CHANNELS, load_bnci  # noqa: E402

path = DATA / "eeg" / "bnci2014_001" / f"A{SUBJECT:02d}E.mat"
print(f"\n1. Raw EEG file: {path}  ({path.stat().st_size / 1e6:.0f} MB, public BCI Competition IV-2a data)")
sess = load_bnci(SUBJECT, "E")
n_trials = {c: sum(int((r.labels == k).sum()) for r in sess.runs) for k, c in enumerate(["left hand", "right hand"])}
print(f"  session E (recorded on day 2): {len(sess.runs)} runs, {len(BNCI_CHANNELS)} EEG channels, "
      f"resampled to {CFG.eeg.fs} Hz, {sum(r.X.shape[1] for r in sess.runs) / CFG.eeg.fs / 60:.1f} minutes")
print(f"  imagery trials: {n_trials}")
check("raw EEG loads with 22 channels", sess.runs[1].X.shape[0] == 22, f"array shape {sess.runs[1].X.shape}")

run = sess.runs[1]
cue = int(run.cues[np.where(run.labels == 0)[0][0]])
ci3, ci4 = BNCI_CHANNELS.index("C3"), BNCI_CHANNELS.index("C4")
t = (np.arange(cue - 2 * CFG.eeg.fs, cue + 4 * CFG.eeg.fs) - cue) / CFG.eeg.fs
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(t, run.X[ci3, cue - 2 * CFG.eeg.fs:cue + 4 * CFG.eeg.fs], lw=0.7, label="C3 (left motor area)")
ax.plot(t, run.X[ci4, cue - 2 * CFG.eeg.fs:cue + 4 * CFG.eeg.fs] - 40, lw=0.7, label="C4 (right motor area), shifted")
ax.axvline(0, c="k", ls=":"); ax.text(0.05, ax.get_ylim()[1] * 0.9, "cue: imagine LEFT hand")
ax.set_xlabel("seconds from cue"); ax.set_ylabel("microvolts"); ax.legend(fontsize=8, loc="lower left")
ax.set_title(f"Real EEG, user A{SUBJECT:02d}, one left-hand imagery trial")
show(fig, "1_raw_eeg.png")

# %% 2. Real decoder: the trained EEGNet decodes that trial live, window by window
from neuronav.demo import load_decoder  # noqa: E402
from neuronav.eeg import stream_windows  # noqa: E402

print("\n2. Decoder (EEGNet, trained on day 1 only)")
dec, meta = load_decoder(f"A{SUBJECT:02d}")
n_params = sum(p.numel() for p in dec.net.parameters())
print(f"  model file: {OUT / 'decoders' / f'A{SUBJECT:02d}' / 'model.pt'}  ({n_params:,} parameters)")
W, tw = stream_windows(run, cue)
t0 = time.perf_counter()
P = np.stack([dec.proba(w[None])[0] for w in W])
ms = (time.perf_counter() - t0) / len(W) * 1000
print("  window end (s)   p(left)  p(right)  p(rest)")
for ti, p in zip(tw[::3], P[::3]):
    print(f"  {ti:+13.2f}   {p[0]:7.2f}  {p[1]:8.2f}  {p[2]:7.2f}")
print(f"  this trial: mean p(left) {P[tw >= 2.5, 0].mean():.2f} vs p(right) {P[tw >= 2.5, 1].mean():.2f} "
      "once imagery is under way")
# accuracy on ALL day-2 test trials (runs 2-6), recomputed live, vs the number the MVP reports
hits = []
for r in sess.runs[1:]:
    for c, lab in zip(r.cues, r.labels):
        Wc, tc = stream_windows(r, int(c))
        late = Wc[tc >= 2.5]
        if len(late):
            pc = dec.proba(late)
            hits.extend(pc[:, :2].argmax(1) == lab)
acc_live = float(np.mean(hits))
acc_rep = meta["test_calibrated"]["acc_lr"]
check("left-vs-right accuracy recomputed live = reported", abs(acc_live - acc_rep) < 0.01,
      f"live {acc_live:.3f} on {len(hits)} windows vs reported {acc_rep:.3f}")
check("decoder is fast enough for real time", ms < 250, f"{ms:.1f} ms per window; a new window arrives every 250 ms")
fig, ax = plt.subplots(figsize=(9, 3))
for k, (c, col) in enumerate(zip(["left hand", "right hand", "rest"], ["#3a86ff", "#fb8500", "#2a9d8f"])):
    ax.plot(tw, P[:, k], "o-", c=col, label=c, ms=3)
ax.axvline(0, c="k", ls=":"); ax.set_ylim(0, 1); ax.set_xlabel("end of the 2 s window, seconds from cue")
ax.set_ylabel("probability"); ax.legend(fontsize=8); ax.set_title("Live decoder output on that trial")
show(fig, "2_decoder_live.png")

# %% 3. The demo video's decoder bars: recompute them and compare with what the video recorded
from neuronav.demo import SCENES, EEGStream  # noqa: E402

print("\n3. Recomputing the decoder bars shown in the demo video")
worst = 0.0
for idx, (sc, logged) in enumerate(zip(SCENES, DEMO_LOG), start=1):
    stream = EEGStream(SUBJECT, sc.target, SEED + idx)     # same real EEG the video used
    live = np.stack([dec.proba(stream.next_window()[None])[0] for _ in logged["log"]])
    rec = np.array([s["p_eeg"] for s in logged["log"]])
    diff = float(np.abs(live - rec).max())
    worst = max(worst, diff)
    print(f"  scene {idx} (user wants {sc.target}): {len(rec)} steps, EEG = {stream.info}, "
          f"largest difference {diff:.1e}")
check("video's decoder bars = live decoder output", worst < 1e-4, f"max difference {worst:.1e} over all steps")

# %% 4. Real vision: run SegFormer live on a corridor frame and compare with what the demo used
import cv2  # noqa: E402

from neuronav.demo import _overlay  # noqa: E402
from neuronav.vision import Segmenter, analyze  # noqa: E402

print("\n4. Vision model (SegFormer-B0, ADE20K weights, used without retraining)")
clip = "pexels_5203511"
vis = np.load(OUT / "vision" / f"{clip}.npz", allow_pickle=True)
k = len(vis["frame_idx"]) // 2
cap = cv2.VideoCapture(str(DATA / "video" / f"{clip}.mp4"))
for _ in range(int(vis["frame_idx"][k]) + 1):
    ok, frame = cap.read()
seg_model = Segmenter()
t0 = time.perf_counter()
seg = seg_model(frame)
vis_ms = (time.perf_counter() - t0) * 1000
fv = analyze(seg)
agree = float((seg == vis["seg"][k]).mean())
print(f"  frame {int(vis['frame_idx'][k])} of {clip}.mp4, segmented live in {vis_ms:.0f} ms on the CPU")
print("  branch confidence from this frame alone: " +
      "  ".join(f"{b} {p:.2f}" for b, p in zip(BRANCHES, fv.p)) +
      f"   (the demo smooths these over frames: " + "  ".join(f"{b} {p:.2f}" for b, p in zip(BRANCHES, vis["probs"][k])) + ")")
print(f"  side openings found: {[(o[0], round(float(o[5]), 2)) for o in fv.openings]},  obstacle score {fv.obstacle:.2f}")
check("live segmentation = the segmentation the demo used", agree > 0.99, f"{agree:.2%} of pixels identical")
check("vision runs at a usable rate on CPU", vis_ms < 1000, f"{vis_ms:.0f} ms per frame (about {1000 / vis_ms:.1f} frames/s)")
ov = _overlay(cv2.resize(frame, (960, 540)), seg, list(fv.openings), fv.obstacle)
fig, ax = plt.subplots(figsize=(9, 5))
ax.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); ax.axis("off")
ax.set_title("Live SegFormer output: green floor, boxes = openings, red = obstacle")
show(fig, "4_vision_live.png")

# %% 5. Fusion + speed: replay the three demo scenes and compare every decision with the video
from neuronav.demo import dry_run  # noqa: E402

print("\n5. Fusion and speed control: replaying the demo's three scenes (no drawing)")
t0 = time.perf_counter()
replay = dry_run(SUBJECT, SEED)
print(f"  replayed in {time.perf_counter() - t0:.1f} s")
same = True
for r, v in zip(replay, DEMO_LOG):
    match = (r["choice"] == v["choice"] and abs(r["decided_before_m"] - v["decided_before_m"]) < 1e-6
             and r["time_s"] == v["time_s"] and r["wait_s"] == v["wait_s"])
    same &= match
    print(f"  scene {r['scene']}: user wants {r['target']}, chair chose {r['choice']} "
          f"{r['decided_before_m']:.2f} m before the junction, {r['time_s']:.2f} s, waited {r['wait_s']:.2f} s"
          f"   video: {v['choice']}, {v['decided_before_m']:.2f} m  -> {'same' if match else 'DIFFERENT'}")
check("live replay makes the same decisions as the video", same)
s1 = DEMO_LOG[0]["log"]
tt = [s["t"] for s in s1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
post = [dict(zip(s["branches"], s["post"])) for s in s1]
for b, col in zip(BRANCHES, ["#3a86ff", "#2a9d8f", "#fb8500"]):
    ax[0].plot(tt, [p.get(b, np.nan) for p in post], c=col, label=b)
ax[0].axhline(CFG.fusion.commit_p, c="k", ls=":", lw=0.8); ax[0].set_title("Scene 1: fused belief per direction")
ax[0].set_xlabel("time (s)"); ax[0].legend(fontsize=8)
ax[1].plot(tt, [s["v"] for s in s1], c="#6d597a"); ax[1].set_title("Scene 1: chair speed (m/s)")
ax[1].set_xlabel("time (s)")
show(fig, "5_fusion_scene1.png")

# %% 6. Real-time budget for one 0.25 s control step
from neuronav.fusion import BranchFusion, speed  # noqa: E402

f = BranchFusion({"L": 0.8, "S": 0.9, "R": 0.4}, dec.class_prior)
t0 = time.perf_counter()
for p in P:
    post_ = f.update(p, dist=5.0); speed(post_, False, 5.0)
fus_ms = (time.perf_counter() - t0) / len(P) * 1000
total = ms + fus_ms + vis_ms
print(f"\n6. One control step on this laptop's CPU: decoder {ms:.1f} ms + fusion {fus_ms:.2f} ms + "
      f"vision {vis_ms:.0f} ms = {total:.0f} ms")
check("decoder + fusion fit in the 250 ms step", ms + fus_ms < 250, f"{ms + fus_ms:.1f} ms")
print("  (vision can run in parallel at its own rate; a GPU would make it faster)")

# %% 7. Summary
print("\n" + "=" * 70)
for name, ok, detail in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
print("=" * 70)
print(f"{sum(ok for _, ok, _ in RESULTS)} of {len(RESULTS)} checks passed.")
print("Real: EEG recordings, decoder, vision model, fusion, speed control.  "
      "Simulated: chair motion and distance (the video has no depth sensor).")
