"""Train + calibrate one EEG decoder per BCI IV-2a subject and export its real-time streams.

Protocol (honest, cross-session):
  day 1 (session T): train EEGNet on 70% of trials, early-stop on 10%, calibrate on 20%
                     (temperature scaling + conformal threshold). Euclidean alignment uses T.
  day 2 (session E): the first run is used *unlabelled* to re-estimate the alignment matrix
                     ("the first few minutes of use"); runs 2-6 are the test set.
Outputs per subject in outputs/decoders/<subject>/:
  model.pt, meta.json (temperature, conformal threshold, metrics), streams.npz
  streams.npz holds the decoder's output for every 0.25 s step of every test trial (19 steps
  from 0.5 s before the cue to 4 s after it) and for the rest pauses, calibrated and raw.
  The simulator replays these streams, so every virtual user is driven by real EEG.

    python scripts/train_bnci.py            # all 9 subjects
    python scripts/train_bnci.py 1 3        # some subjects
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
from neuronav.config import CFG, OUT  # noqa: E402
from neuronav.decoder import (CalibratedDecoder, _split_groups, fit_conformal,  # noqa: E402
                              fit_temperature, summarize, train_eegnet)
from neuronav.eeg import (apply_ea, ea_matrix, load_bnci, rest_stream_windows,  # noqa: E402
                          stream_windows, training_windows, _cut)

torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))


def unlabelled_windows(run, every_s=1.0):
    fs = CFG.eeg.fs
    W = int(CFG.eeg.win_s * fs)
    return _cut(run.X, range(0, run.X.shape[1] - W, int(every_s * fs)))


def export_streams(dec, sess, run_ids, T_day1):
    mi_cal, mi_raw, mi_lab, rest_cal, rest_raw = [], [], [], [], []
    mi_calT, rest_calT = [], []
    T_now = dec.temperature
    for ri in run_ids:
        run = sess.runs[ri]
        for cue, lab in zip(run.cues, run.labels):
            w, t = stream_windows(run, cue)
            if len(w) != 19:
                continue
            mi_cal.append(dec.proba(w)); mi_raw.append(dec.proba(w, calibrated=False)); mi_lab.append(lab)
            dec.temperature = T_day1; mi_calT.append(dec.proba(w)); dec.temperature = T_now
        for seg in run.rest:
            w = rest_stream_windows(run, seg)
            if len(w):
                rest_cal.append(dec.proba(w)); rest_raw.append(dec.proba(w, calibrated=False))
                dec.temperature = T_day1; rest_calT.append(dec.proba(w)); dec.temperature = T_now
    pad = lambda arrs: np.array(arrs, dtype=object)  # noqa: E731  (rest segments differ in length)
    return dict(mi_cal=np.stack(mi_cal), mi_calT=np.stack(mi_calT), mi_raw=np.stack(mi_raw),
                mi_lab=np.array(mi_lab), stream_t=t, rest_cal=pad(rest_cal),
                rest_calT=pad(rest_calT), rest_raw=pad(rest_raw))


def run_subject(s: int) -> dict:
    t0 = time.time()
    out = OUT / "decoders" / f"A{s:02d}"
    out.mkdir(parents=True, exist_ok=True)

    T = load_bnci(s, "T")
    X, y, g = training_windows(T, seed=s)
    M_T = ea_matrix(X)
    tr, va, ca = _split_groups(g, (0.7, 0.1, 0.2), seed=s)
    net = train_eegnet(apply_ea(X, M_T), y, g, train_mask=tr, val_mask=va)
    dec = CalibratedDecoder(net=net, ea=M_T)
    z_cal = dec.logits(X[ca])
    dec.temperature = fit_temperature(z_cal, y[ca])
    p_cal = dec.proba(X[ca])
    dec.q_hat = fit_conformal(p_cal, y[ca], CFG.train.conformal_alpha)
    dec.class_prior = np.bincount(y[tr], minlength=3) / tr.sum()

    E = load_bnci(s, "E")
    dec.ea = ea_matrix(unlabelled_windows(E.runs[0]))      # day-2 alignment, no labels used
    test_runs = list(range(1, len(E.runs)))
    Xe, ye, _ = training_windows(E, run_ids=test_runs, seed=s)
    raw = summarize(dec.proba(Xe, calibrated=False), ye)
    calT = summarize(dec.proba(Xe), ye, dec)               # calibrated on day 1 only
    T_day1, q_day1 = dec.temperature, dec.q_hat
    # day-2 check: re-fit only the temperature + conformal threshold on run 1 of day 2
    # (~6 minutes of cued trials, no retraining). This is what a real system would do daily.
    X0, y0, _ = training_windows(E, run_ids=[0], seed=s)
    dec.temperature = fit_temperature(dec.logits(X0), y0)
    dec.q_hat = fit_conformal(dec.proba(X0), y0, CFG.train.conformal_alpha)
    cal = summarize(dec.proba(Xe), ye, dec)

    torch.save(net.state_dict(), out / "model.pt")
    streams = export_streams(dec, E, test_runs, T_day1)
    np.savez_compressed(out / "streams.npz", **streams)
    meta = dict(subject=f"A{s:02d}", temperature=dec.temperature, q_hat=dec.q_hat,
                temperature_day1=T_day1, q_hat_day1=q_day1, test_calibrated_day1=calT,
                class_prior=dec.class_prior.tolist(), n_ch=int(X.shape[1]), n_t=int(X.shape[2]),
                test_uncalibrated=raw, test_calibrated=cal, train_seconds=round(time.time() - t0, 1))
    np.save(out / "ea_E.npy", dec.ea)
    np.save(out / "ea_T.npy", M_T)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"A{s:02d}: 3-class acc {cal['acc']:.3f} | left/right acc {cal['acc_lr']:.3f} | "
          f"ECE raw {raw['ece']:.3f} / day-1 cal {calT['ece']:.3f} / day-2 cal {cal['ece']:.3f} | "
          f"coverage day-1 {calT['coverage']:.2f} / day-2 {cal['coverage']:.2f} | {meta['train_seconds']} s", flush=True)
    return meta


if __name__ == "__main__":
    subs = [int(a) for a in sys.argv[1:]] or list(range(1, 10))
    for s in subs:
        run_subject(s)
