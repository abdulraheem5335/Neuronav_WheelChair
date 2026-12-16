"""Collect run results into tables for notebooks, the website and the report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from arm_pipeline.data.bci2a import ROOT

RUNS_DIR = ROOT / "runs"


def load_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(runs_dir.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        c, t = m["config"], m["test"]
        ec = c.get("epochs_cfg", {})
        rows.append({
            "run": f.parent.name, "model": c["model"], "protocol": c["protocol"], "subject": c["subject"],
            "seed": c["seed"], "tag": c.get("tag", ""), "window_s": ec.get("window"),
            "accuracy": t["accuracy"], "kappa": t["kappa"], "f1": t["f1_macro"], "ece": t["ece"],
            "ece_softmax": m.get("test_deterministic", {}).get("ece"),
            "auroc_error": t.get("auroc_error_entropy"), "temperature": m.get("temperature"),
            "tau": (m.get("gate_recommendation") or {}).get("tau"),
            "latency_ms": m.get("latency_ms_per_window"), "n_params": m.get("n_params"),
            "train_seconds": m.get("train", {}).get("train_seconds"),
        })
    return pd.DataFrame(rows)


def leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std per (model, protocol, tag), averaged over subjects and seeds."""
    if df.empty:
        return df
    g = df.groupby(["model", "protocol", "tag"], dropna=False)
    out = g.agg(runs=("accuracy", "size"), subjects=("subject", "nunique"),
                acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                kappa_mean=("kappa", "mean"), ece_mean=("ece", "mean"),
                latency_ms=("latency_ms", "mean")).reset_index()
    out[["acc_mean", "acc_std"]] = out[["acc_mean", "acc_std"]] * 100
    return out.sort_values("acc_mean", ascending=False).round(3)


def per_subject(df: pd.DataFrame, value: str = "accuracy") -> pd.DataFrame:
    """Subjects as rows, model/protocol/tag as columns (mean over seeds)."""
    if df.empty:
        return df
    key = df["model"] + " · " + df["protocol"] + np.where(df["tag"] != "", " · " + df["tag"], "")
    return df.assign(config=key).pivot_table(index="subject", columns="config", values=value, aggfunc="mean")
