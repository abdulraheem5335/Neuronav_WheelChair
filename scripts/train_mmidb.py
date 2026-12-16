"""Calibration-free decoders for the 109-person PhysioNet EEGMMIDB (left fist / right fist / rest).

Each person has only ~6 minutes of imagery, too little to train a personal model. So:
  * 5 folds over people: EEGNet is trained on ~80% of the people, tested on the others.
  * Euclidean alignment per person, computed from their first run *without labels*.
  * Default = zero calibration: the temperature is fitted on held-out *training* people.
    Ablation = per-user calibration: temperature re-fitted on the person's first run (R04).
  * Test streams come from runs R08 + R12 (never used for anything else).
Streams are exported in the same format as train_bnci.py, so the same simulator runs on them
("calT" = zero-calibration, "cal" = per-user temperature, "raw" = uncalibrated).

    python scripts/train_mmidb.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronav.config import CFG, DATA, OUT  # noqa: E402
from neuronav.decoder import (CalibratedDecoder, fit_conformal, fit_temperature,  # noqa: E402
                              summarize, train_eegnet)
from neuronav.eeg import (apply_ea, ea_matrix, load_eegmmidb, rest_stream_windows,  # noqa: E402
                          stream_windows, training_windows)

torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
BAD = {88, 92, 100, 104}          # known recordings with wrong sampling rate / annotations


def available():
    subs = []
    for s in range(1, 110):
        if s in BAD:
            continue
        d = DATA / "eeg" / "eegmmidb" / f"S{s:03d}"
        if all((d / f"S{s:03d}R{r:02d}.edf").exists() for r in (4, 8, 12)):
            subs.append(s)
    return subs


def prepare(s):
    """Aligned training windows of one person, kept small (float32, 0.5 s step) so 105 people
    fit in a laptop's RAM; the raw recording is re-loaded later only for test people."""
    sess = load_eegmmidb(s)
    X, y, g = training_windows(sess, rest_per_trial=3, seed=s)
    keep = np.arange(len(y)) % 2 == 0
    X0, _, _ = training_windows(sess, run_ids=[0], rest_per_trial=10, seed=s)
    M = ea_matrix(X0)                                   # alignment from the first run, unlabelled
    return dict(s=s, X=apply_ea(X[keep], M).astype(np.float32), y=y[keep], g=g[keep], M=M)


def export(dec, sess, T_pop, T_user):
    keys = {"cal": T_user, "calT": T_pop}
    out = {f"mi_{k}": [] for k in ("cal", "calT", "raw")}
    out.update({f"rest_{k}": [] for k in ("cal", "calT", "raw")})
    labs = []
    for ri in (1, 2):
        run = sess.runs[ri]
        for cue, lab in zip(run.cues, run.labels):
            w, t = stream_windows(run, cue)
            if len(w) != 19:
                continue
            labs.append(lab)
            out["mi_raw"].append(dec.proba(w, calibrated=False))
            for k, T in keys.items():
                dec.temperature = T; out[f"mi_{k}"].append(dec.proba(w))
        for seg in run.rest:
            w = rest_stream_windows(run, seg)
            if len(w):
                out["rest_raw"].append(dec.proba(w, calibrated=False))
                for k, T in keys.items():
                    dec.temperature = T; out[f"rest_{k}"].append(dec.proba(w))
    def objarr(v):                    # np.array(list, dtype=object) collapses equal-length pauses
        a = np.empty(len(v), dtype=object)
        for i, x in enumerate(v):
            a[i] = np.asarray(x, dtype=np.float32)
        return a
    res = {k: (np.stack(v) if k.startswith("mi_") else objarr(v)) for k, v in out.items()}
    res["mi_lab"] = np.array(labs)
    res["stream_t"] = t
    return res


def main():
    subs = available()
    print(f"{len(subs)} people with complete imagery runs", flush=True)
    data = {}
    for s in subs:
        try:
            data[s] = prepare(s)
        except Exception as e:  # noqa: BLE001
            print(f"skip S{s:03d}: {e}", flush=True)
        if len(data) % 20 == 0:
            print(f"prepared {len(data)} people", flush=True)
    subs = sorted(data)
    rng = np.random.default_rng(0)
    order = rng.permutation(subs)
    folds = np.array_split(order, 5)
    for fi, test in enumerate(folds):
        t0 = time.time()
        train = [s for s in subs if s not in set(test)]
        val_people = set(rng.choice(train, max(3, len(train) // 10), replace=False))
        X = np.concatenate([data[s]["X"] for s in train])
        y = np.concatenate([data[s]["y"] for s in train])
        who = np.concatenate([np.full(len(data[s]["y"]), s) for s in train])
        va = np.isin(who, list(val_people))
        cfg = CFG.train
        cfg.epochs, cfg.patience = 40, 6
        net = train_eegnet(X, y, who, train_mask=~va, val_mask=va, cfg=cfg)
        dec = CalibratedDecoder(net=net, ea=None)
        T_pop = fit_temperature(dec.logits(X[va]), y[va])
        dec.temperature = T_pop
        q_pop = fit_conformal(dec.proba(X[va]), y[va], CFG.train.conformal_alpha)
        prior = np.bincount(y[~va], minlength=3) / (~va).sum()
        print(f"fold {fi}: trained on {len(train)} people in {time.time() - t0:.0f} s, T_pop={T_pop:.2f}", flush=True)
        for s in test:
            d = data[s]
            sess = load_eegmmidb(s)
            udec = CalibratedDecoder(net=net, ea=d["M"], temperature=T_pop, q_hat=q_pop, class_prior=prior)
            X0, y0, _ = training_windows(sess, run_ids=[0], seed=s)
            T_user = fit_temperature(udec.logits(X0), y0)
            Xt, yt, _ = training_windows(sess, run_ids=[1, 2], seed=s)
            udec.temperature = T_pop
            zero = summarize(udec.proba(Xt), yt, udec)
            raw = summarize(udec.proba(Xt, calibrated=False), yt)
            udec.temperature = T_user
            user = summarize(udec.proba(Xt), yt)
            od = OUT / "decoders" / f"S{s:03d}"
            od.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(od / "streams.npz", **export(udec, sess, T_pop, T_user))
            (od / "meta.json").write_text(json.dumps(dict(
                subject=f"S{s:03d}", fold=fi, class_prior=prior.tolist(), temperature_pop=T_pop,
                temperature_user=T_user, test_calibrated=zero, test_uncalibrated=raw,
                test_user_calibrated=user), indent=1))
        print(f"fold {fi} exported {len(test)} people", flush=True)


if __name__ == "__main__":
    main()
