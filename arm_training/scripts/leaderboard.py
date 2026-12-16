"""Print the leaderboard (per model/protocol) and per-run rows; also writes reports/leaderboard.csv."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = []
    for f in sorted((ROOT / "runs").glob("*/metrics.json")):
        m = json.loads(f.read_text())
        c, t = m["config"], m["test"]
        det = m.get("test_deterministic", {})
        rows.append({
            "run": f.parent.name, "model": c["model"], "protocol": c["protocol"], "subject": c["subject"],
            "seed": c["seed"], "tag": c.get("tag", ""), "accuracy": t["accuracy"], "kappa": t["kappa"],
            "f1": t["f1_macro"], "ece": t["ece"], "ece_softmax": det.get("ece"),
            "auroc_err": t.get("auroc_error_entropy"), "temperature": m.get("temperature"),
            "best_epoch": m.get("train", {}).get("best_epoch"), "latency_ms": m.get("latency_ms_per_window"),
        })
    if not rows:
        print("no runs yet")
        return
    print(f"{'model':8} {'protocol':8} {'S':>2} {'seed':>4} {'acc':>6} {'kappa':>6} {'ECE':>6} {'ECEsm':>6} {'AUROC':>6} {'T':>5} {'ep':>4}")
    for r in sorted(rows, key=lambda r: (r["model"], r["protocol"], r["subject"], r["seed"])):
        f = lambda v, p=3: "–" if v is None else f"{v:.{p}f}"  # noqa: E731
        print(f"{r['model']:8} {r['protocol']:8} {r['subject']:>2} {r['seed']:>4} {r['accuracy']:6.3f} {r['kappa']:6.3f} "
              f"{r['ece']:6.3f} {f(r['ece_softmax']):>6} {f(r['auroc_err']):>6} {f(r['temperature'], 2):>5} {f(r['best_epoch'], 0):>4}")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["protocol"], r["tag"])].append(r)
    print("\nLEADERBOARD (mean ± std over subjects x seeds)")
    for (model, protocol, tag), rs in sorted(groups.items()):
        acc = np.array([r["accuracy"] for r in rs])
        kap = np.array([r["kappa"] for r in rs])
        print(f"  {model:8} {protocol:8} {tag:6} n={len(rs):2}  acc {acc.mean()*100:5.1f} ± {acc.std()*100:4.1f}  "
              f"kappa {kap.mean():.3f}  ECE {np.mean([r['ece'] for r in rs]):.3f}")
    out = ROOT / "reports" / "leaderboard.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
