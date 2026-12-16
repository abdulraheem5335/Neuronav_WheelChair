"""Evaluation protocols. Leakage rules are enforced here:

- within:  train/val = subject's T session (stratified 80/20), test = subject's E session.
- loso:    train = T+E of 7 subjects, val = T+E of the 8th, test = held-out subject's E session.
- loso_ea: as loso, each subject aligned with its own Euclidean-Alignment reference. The held-out
           subject's reference comes from its *unlabelled* T session only; its labels are never used.

Test data are only touched once, after training/temperature fitting are finished.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from arm_pipeline.data import bci2a
from arm_pipeline.models.classical import CSPLDA
from arm_pipeline.models.registry import build_model
from arm_pipeline.preprocessing.alignment import ea_apply, ea_reference
from arm_pipeline.training.trainer import TrainConfig, train_model
from arm_pipeline.uncertainty.gate import recommend_tau
from arm_pipeline.uncertainty.mc_dropout import fit_temperature, mc_logits, summarize
from arm_pipeline.uncertainty.metrics import uncertainty_report

RUNS_DIR = bci2a.ROOT / "runs"


@dataclass
class ExperimentConfig:
    model: str = "eegnet"
    protocol: str = "within"           # within | loso | loso_ea
    subject: int = 1                   # test subject
    seed: int = 0
    model_hp: dict = field(default_factory=dict)
    train: TrainConfig = field(default_factory=TrainConfig)
    epochs_cfg: bci2a.EpochConfig = field(default_factory=bci2a.EpochConfig)
    mc_passes: int = 30
    val_fraction: float = 0.2          # within-subject: part of session T held out for calibration only
    tag: str = ""


@dataclass
class Split:
    x_train: np.ndarray   # long epochs (n, C, T_long)
    y_train: np.ndarray
    x_val: np.ndarray     # fixed windows
    y_val: np.ndarray
    x_test: np.ndarray    # fixed windows
    y_test: np.ndarray
    test_flags: dict
    ea_ref_test: np.ndarray | None   # R^-1/2 for the test subject (used online)


def _val_subject(test: int) -> int:
    others = [s for s in bci2a.SUBJECTS if s != test]
    return others[test % len(others)]  # deterministic rotation, never the test subject


def make_split(cfg: ExperimentConfig) -> Split:
    ec = cfg.epochs_cfg
    s = cfg.subject
    fs = ec.preprocess.fs
    win_off = int(round((ec.eval_offset - ec.tmin) * fs))
    win = int(round(ec.window * fs))
    fixed = lambda x: x[:, :, win_off:win_off + win]  # noqa: E731
    test_ep = bci2a.load_epochs(s, "E", ec)
    flags = {"rejected": test_ep.rejected, "touches_sentinel": test_ep.touches_bad,
             "high_eog": test_ep.eog_rms > np.percentile(test_ep.eog_rms, 90)}

    if cfg.protocol == "within":
        tr = bci2a.load_epochs(s, "T", ec)
        if cfg.val_fraction <= 0:  # benchmark mode: all of session T trains the model, no calibration
            empty = np.zeros((0, *fixed(tr.x).shape[1:]), np.float32)
            return Split(tr.x, tr.y, empty, np.zeros(0, np.int64), fixed(test_ep.x), test_ep.y, flags, None)
        idx_tr, idx_va = train_test_split(np.arange(len(tr.y)), test_size=cfg.val_fraction, stratify=tr.y,
                                          random_state=cfg.seed)
        return Split(tr.x[idx_tr], tr.y[idx_tr], fixed(tr.x[idx_va]), tr.y[idx_va],
                     fixed(test_ep.x), test_ep.y, flags, None)

    if cfg.protocol not in ("loso", "loso_ea"):
        raise ValueError(cfg.protocol)
    use_ea = cfg.protocol == "loso_ea"
    val_s = _val_subject(s)
    train_s = [k for k in bci2a.SUBJECTS if k not in (s, val_s)]

    def subject_data(k: int):
        eps = [bci2a.load_epochs(k, sess, ec) for sess in ("T", "E")]
        x = np.concatenate([e.x for e in eps])
        y = np.concatenate([e.y for e in eps])
        if use_ea:  # unsupervised: reference from this subject's own windows, labels unused
            x = ea_apply(x, ea_reference(fixed(x)))
        return x, y

    xs, ys = zip(*(subject_data(k) for k in train_s))
    xv, yv = subject_data(val_s)
    x_test = fixed(test_ep.x)
    ref = None
    if use_ea:
        unlabelled = fixed(bci2a.load_epochs(s, "T", ec).x)  # labels of the test subject never read
        ref = ea_reference(unlabelled)
        x_test = ea_apply(x_test, ref)
    return Split(np.concatenate(xs), np.concatenate(ys), fixed(xv), yv, x_test, test_ep.y, flags, ref)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=bci2a.ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def _to_jsonable(o):
    if isinstance(o, dict):
        return {k: _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if hasattr(o, "__dataclass_fields__"):
        return _to_jsonable(asdict(o))
    if isinstance(o, np.generic):
        return o.item()
    return o


def completed_run(cfg: ExperimentConfig) -> Path | None:
    """An earlier finished run with the same configuration (metrics.json written last), if any."""
    suffix = f"_{cfg.model}_{cfg.protocol}_S{cfg.subject:02d}_seed{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "")
    want = _to_jsonable(cfg)
    for d in sorted(RUNS_DIR.glob(f"*{suffix}"), reverse=True):
        f = d / "metrics.json"
        if d.name.endswith(suffix) and f.exists():
            try:
                if json.loads(f.read_text()).get("config") == want:
                    return d
            except json.JSONDecodeError:
                continue
    return None


def run_experiment(cfg: ExperimentConfig, log=print, resume: bool = True) -> Path:
    """Train + evaluate one configuration. With resume=True an identical finished run is reused,
    so an interrupted notebook can simply be re-run."""
    if resume and (done := completed_run(cfg)) is not None:
        log(f"[skip] already finished: {done.name}")
        return done
    t0 = time.time()
    ec = cfg.epochs_cfg
    fs = ec.preprocess.fs
    win = int(round(ec.window * fs))
    crop_range = (0, int(round((ec.tmax - ec.tmin - ec.window) * fs)))
    split = make_split(cfg)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg.model}_{cfg.protocol}_S{cfg.subject:02d}_seed{cfg.seed}"
    out = RUNS_DIR / (name + (f"_{cfg.tag}" if cfg.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    log(f"[{name}] train={len(split.y_train)} val={len(split.y_val)} test={len(split.y_test)}")

    result: dict = {"config": _to_jsonable(cfg), "git": _git_hash(), "name": out.name}
    if cfg.model == "csp_lda":
        off = int(round((ec.eval_offset - ec.tmin) * fs))
        clf = CSPLDA().fit(split.x_train[:, :, off:off + win], split.y_train)
        probs = clf.predict_proba(split.x_test)
        summ = {"probs": probs, "entropy": -(probs * np.log(probs + 1e-12)).sum(1) / np.log(probs.shape[1]),
                "mutual_info": np.zeros(len(probs))}
        result["test"] = uncertainty_report(split.y_test, summ, split.test_flags)
    else:
        model = build_model(cfg.model, split.x_train.shape[1], win, 4, fs, **cfg.model_hp)
        result["n_params"] = int(sum(p.numel() for p in model.parameters()))
        result["train"] = train_model(model, split.x_train, split.y_train, split.x_val, split.y_val,
                                      win, crop_range, cfg.train, log=log)
        has_val = len(split.y_val) > 0
        temperature = fit_temperature(mc_logits(model, split.x_val, passes=1)[0], split.y_val) if has_val else 1.0
        result["temperature"] = temperature
        # --- test set touched once, after everything is fixed ---
        det = summarize(mc_logits(model, split.x_test, passes=1), 1.0)
        det_t = summarize(mc_logits(model, split.x_test, passes=1), temperature)
        mc_l = mc_logits(model, split.x_test, passes=cfg.mc_passes)
        mc = summarize(mc_l, temperature)
        result["test"] = uncertainty_report(split.y_test, mc, split.test_flags)           # MC + T (deployed)
        result["test_deterministic"] = uncertainty_report(split.y_test, det, split.test_flags)
        result["test_temperature_only"] = uncertainty_report(split.y_test, det_t, split.test_flags)
        extra = {}
        if has_val:
            val_mc = summarize(mc_logits(model, split.x_val, passes=cfg.mc_passes), temperature)
            result["gate_recommendation"] = recommend_tau(val_mc["probs"], split.y_val)
            extra = {"val_probs": val_mc["probs"], "val_entropy": val_mc["entropy"], "y_val": split.y_val}
        np.savez(out / "predictions.npz", y_test=split.y_test, probs=mc["probs"], entropy=mc["entropy"],
                 mutual_info=mc["mutual_info"], **extra,
                 **{f"flag_{k}": v for k, v in split.test_flags.items()})
        # timing on one window, as the live pipeline would run it
        x1 = split.x_test[:1]
        tt = time.perf_counter()
        for _ in range(10):
            mc_logits(model, x1, passes=cfg.mc_passes)
        result["latency_ms_per_window"] = (time.perf_counter() - tt) / 10 * 1000
        torch.save({"model": cfg.model, "model_hp": cfg.model_hp, "state_dict": model.state_dict(),
                    "n_channels": split.x_train.shape[1], "n_samples": win, "fs": fs,
                    "temperature": temperature, "ea_ref": split.ea_ref_test,
                    "epoch_cfg": _to_jsonable(ec), "protocol": cfg.protocol, "subject": cfg.subject},
                   out / "model.pt")
    result["wall_seconds"] = time.time() - t0
    (out / "metrics.json").write_text(json.dumps(_to_jsonable(result), indent=1))
    t = result["test"]
    log(f"[{name}] test acc={t['accuracy']:.3f} kappa={t['kappa']:.3f} ece={t['ece']:.3f} ({result['wall_seconds']:.0f}s)")
    return out
