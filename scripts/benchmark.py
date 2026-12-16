"""Virtual-user benchmark: every method drives the same routes with the same real EEG.

Fair tuning: the fusion settings (lambda, hazard, commit threshold) for user u are chosen
on the *other* users only (leave-one-user-out), then u is tested with them.

    python scripts/benchmark.py                       # BCI IV-2a users (outputs/decoders/A*)
    python scripts/benchmark.py --glob "S*" --tag mmidb
Writes outputs/benchmark/results_<tag>.csv, summary_<tag>.csv, per_user_<tag>.csv, chosen_<tag>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronav.config import CFG, OUT  # noqa: E402
from neuronav.sim import METHODS, make_route, run_route  # noqa: E402

GRID = list(itertools.product([0.15, 0.25, 0.4], [0.05, 0.1], [0.9, 0.95]))  # lambda, hazard, commit


def load_user(d: Path):
    s = dict(np.load(d / "streams.npz", allow_pickle=True))
    meta = json.loads((d / "meta.json").read_text())
    return s, np.array(meta["class_prior"]), meta


def _set(cfg):
    CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = cfg


def grid_user(args):
    ud, routes = args
    s, prior, _ = load_user(ud)
    out = []
    for cfg in GRID:
        _set(cfg)
        acc, tm = [], []
        for r in range(routes):
            res = run_route("ours", make_route(np.random.default_rng(1000 + r)), s, prior, seed=r)
            acc.append(res["junction_acc"]); tm.append(res["time"])
        out.append(dict(user=ud.name, cfg=cfg, acc=float(np.mean(acc)), time=float(np.mean(tm))))
    return out


def eval_user(args):
    ud, routes, cfg = args
    s, prior, meta = load_user(ud)
    _set(cfg)
    rows = []
    for r in range(routes):
        route = make_route(np.random.default_rng(1000 + r))
        for mth in METHODS:
            res = run_route(mth, route, s, prior, seed=r)
            rows.append(dict(user=ud.name, method=mth, route=r,
                             dec_acc_lr=meta["test_calibrated"]["acc_lr"],
                             dec_acc3=meta["test_calibrated"]["acc"],
                             **{k: v for k, v in res.items() if k != "junctions"}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", type=int, default=40)
    ap.add_argument("--grid_routes", type=int, default=25)
    ap.add_argument("--glob", default="A*")
    ap.add_argument("--tag", default="bnci")
    ap.add_argument("--procs", type=int, default=10)
    args = ap.parse_args()
    users = sorted((OUT / "decoders").glob(args.glob))
    out = OUT / "benchmark"
    out.mkdir(parents=True, exist_ok=True)

    with Pool(args.procs) as pool:
        grid = pd.DataFrame([r for rs in pool.map(grid_user, [(u, args.grid_routes) for u in users]) for r in rs])
        grid["cfg"] = grid["cfg"].apply(tuple)
        chosen = {}
        for u in users:
            others = grid[grid.user != u.name].groupby("cfg")[["acc", "time"]].mean()
            best = others.sort_values(["acc", "time"], ascending=[False, True]).index[0]
            chosen[u.name] = best
        print("chosen (lambda, hazard, commit) per held-out user:", chosen, flush=True)
        rows = [r for rs in pool.map(eval_user, [(u, args.routes, chosen[u.name]) for u in users]) for r in rs]

    df = pd.DataFrame(rows)
    df["speed"] = df["length"] / df["time"]
    df.to_csv(out / f"results_{args.tag}.csv", index=False)
    grid.to_csv(out / f"grid_{args.tag}.csv", index=False)
    (out / f"chosen_{args.tag}.json").write_text(json.dumps({k: list(v) for k, v in chosen.items()}, indent=1))
    agg = dict(route_success=("success", "mean"), junction_acc=("junction_acc", "mean"),
               time_s=("time", "mean"), avg_speed=("speed", "mean"), stops=("stops", "mean"),
               wait_s=("wait", "mean"), collisions=("collisions", "mean"),
               timeouts=("timeouts", "mean"), decided_before_m=("decided_before_m", "mean"))
    summ = df.groupby("method").agg(**agg).reindex(METHODS)
    per_user = df.groupby(["user", "method"]).agg(**agg, dec_acc_lr=("dec_acc_lr", "first"),
                                                   dec_acc3=("dec_acc3", "first")).reset_index()
    summ.to_csv(out / f"summary_{args.tag}.csv")
    per_user.to_csv(out / f"per_user_{args.tag}.csv", index=False)
    with pd.option_context("display.width", 220, "display.precision", 3, "display.max_columns", 20):
        print(summ)


if __name__ == "__main__":
    main()
