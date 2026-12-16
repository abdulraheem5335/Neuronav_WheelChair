"""How often does the demo story come out right? Runs the 3 demo scenes for every BCI IV-2a
user and several seeds (seed = which real trials are used), without drawing.

    python scripts/demo_stats.py      # -> outputs/demo/demo_stats.csv
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronav.config import OUT  # noqa: E402

SEEDS = range(10)


def job(args):
    from neuronav.demo import dry_run
    subject, seed = args
    return [dict(user=f"A{subject:02d}", seed=seed, **{k: r[k] for k in
                 ("scene", "target", "choice", "correct", "decided_before_m", "time_s", "wait_s")})
            for r in dry_run(subject, seed)]


if __name__ == "__main__":
    with Pool(3) as pool:
        rows = [r for rs in pool.map(job, [(s, k) for s in range(1, 10) for k in SEEDS]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "demo" / "demo_stats.csv", index=False)
    print(df.groupby("user")["correct"].mean().round(2).to_string())
    print(df.groupby("target")["correct"].mean().round(2).to_string())
    print("all scenes correct, per user:")
    print(df.groupby(["user", "seed"])["correct"].all().groupby("user").mean().round(2).to_string())
    print("overall", round(df.correct.mean(), 3))
