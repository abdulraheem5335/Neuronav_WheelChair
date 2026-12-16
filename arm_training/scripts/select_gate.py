"""Backfill the validation-selected gate threshold into runs that predate it.

Uses only the saved VALIDATION predictions (val_probs, y_val) in predictions.npz.
  python scripts/select_gate.py [--target-precision 0.85]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arm_pipeline.uncertainty.gate import recommend_tau  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-precision", type=float, default=0.85)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for f in sorted((ROOT / "runs").glob("*/metrics.json")):
        npz = f.parent / "predictions.npz"
        m = json.loads(f.read_text())
        if not npz.exists() or ("gate_recommendation" in m and not a.force):
            continue
        d = np.load(npz)
        rec = recommend_tau(d["val_probs"], d["y_val"], a.target_precision)
        m["gate_recommendation"] = rec
        f.write_text(json.dumps(m, indent=1))
        print(f"{f.parent.name}: tau={rec['tau']:.2f} val precision={rec['val_precision']:.2f} "
              f"coverage={rec['val_coverage']:.2f} ({rec['method']})")


if __name__ == "__main__":
    main()
