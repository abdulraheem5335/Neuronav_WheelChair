"""Re-render the demo video live (about 2 minutes on a laptop CPU).

    python scripts/render_demo.py                   # user A03, seed 0 -> outputs/demo/live_render_A03_seed0.mp4
    python scripts/render_demo.py --subject 4       # the weak-user video

It writes to a new file, so the original demo videos stay untouched. Because everything is
deterministic, the new video makes exactly the same decisions as the original one; the per-scene
results are printed and saved next to it as .json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronav.config import OUT  # noqa: E402
from neuronav.demo import render  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--subject", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = OUT / "demo" / f"live_render_A{a.subject:02d}_seed{a.seed}.mp4"
t0 = time.time()
print(f"Rendering user A{a.subject:02d}, seed {a.seed}: decoding real EEG and fusing with vision, frame by frame...")
path = render(a.subject, a.seed, out=out)
print(f"done in {time.time() - t0:.0f} s -> {path}")
for s in json.loads(path.with_suffix(".json").read_text()):
    print(f"  scene {s['scene']}: user wants {s['target']}, chair chose {s['choice']} "
          f"({'correct' if s['correct'] else 'WRONG'}), decided {s['decided_before_m']:.2f} m before the junction, "
          f"waited {s['wait_s']:.2f} s")
