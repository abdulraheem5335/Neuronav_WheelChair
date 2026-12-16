"""Load real EEG, filter it the way an online system would, and cut it into decoder windows.

Two public datasets are supported:
  * BCI Competition IV-2a (BNCI2014-001): 9 people, 22 channels, 2 sessions (T = training day,
    E = evaluation day). Classes used: left hand, right hand, plus "rest" taken from the pauses.
  * PhysioNet EEGMMIDB: 109 people, 64 channels (we keep 21 over the motor cortex),
    imagery runs 4/8/12 (left fist / right fist / rest).

Everything is resampled to 128 Hz and band-passed 4-38 Hz with a *causal* filter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfilt

from .config import CFG, DATA

BNCI_CHANNELS = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
                 "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
MOTOR_21 = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2",
            "C4", "C6", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]


@dataclass
class Run:
    X: np.ndarray                 # (channels, samples), filtered, 128 Hz, microvolts
    cues: np.ndarray              # sample index of each MI cue
    labels: np.ndarray            # 0 = left hand, 1 = right hand
    rest: list = field(default_factory=list)  # [(start, end)] sample ranges of rest


@dataclass
class Session:
    subject: str
    name: str                     # e.g. "T" / "E" or "R04+R08"
    runs: list
    ch_names: list
    fs: int = CFG.eeg.fs


def _prep(x: np.ndarray, fs_in: float) -> np.ndarray:
    """x: (channels, samples) at fs_in -> causal band-pass at 128 Hz."""
    x = np.nan_to_num(x.astype(np.float64))
    fs = CFG.eeg.fs
    if abs(fs_in - fs) > 1e-6:
        from fractions import Fraction
        fr = Fraction(fs, int(round(fs_in))).limit_denominator(1000)
        x = resample_poly(x, fr.numerator, fr.denominator, axis=1)
    sos = butter(4, CFG.eeg.band, btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x, axis=1).astype(np.float32)


# --------------------------------------------------------------------------- BCI IV-2a
def load_bnci(subject: int, session: str) -> Session:
    """session 'T' (training day) or 'E' (evaluation day)."""
    path = DATA / "eeg" / "bnci2014_001" / f"A{subject:02d}{session}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    fs = CFG.eeg.fs
    runs = []
    for r in np.atleast_1d(mat):
        trial = np.atleast_1d(r.trial)
        if trial.size == 0:          # EOG calibration runs have no trials
            continue
        y = np.atleast_1d(r.y).astype(int)
        X = _prep(np.asarray(r.X)[:, :22].T, float(r.fs))
        scale = fs / float(r.fs)
        t0 = np.round((trial - 1) * scale).astype(int)        # fixation cross (t = 0)
        cue = t0 + 2 * fs                                       # cue at t = 2 s
        keep = np.isin(y, [1, 2])                               # 1 = left hand, 2 = right hand
        # rest = from 0.5 s after the previous MI ended (t = 6.5 s) up to this trial's cue
        rest = []
        for i in range(len(t0)):
            start = (cue[i - 1] + int(4.5 * fs)) if i > 0 else max(0, cue[i] - 3 * fs)
            if cue[i] - start >= int(CFG.eeg.win_s * fs):
                rest.append((start, cue[i]))
        runs.append(Run(X=X, cues=cue[keep], labels=(y[keep] - 1), rest=rest))
    return Session(subject=f"A{subject:02d}", name=session, runs=runs, ch_names=BNCI_CHANNELS)


# --------------------------------------------------------------------------- EEGMMIDB
def load_eegmmidb(subject: int, runs=(4, 8, 12)) -> Session:
    import mne
    mne.set_log_level("ERROR")
    out = []
    names = None
    for run in runs:
        path = DATA / "eeg" / "eegmmidb" / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        clean = {c: c.strip(".").upper() for c in raw.ch_names}
        want = [c.upper() for c in MOTOR_21]
        pick = [orig for orig, c in clean.items() if c in want]
        pick = sorted(pick, key=lambda o: want.index(clean[o]))
        names = [MOTOR_21[want.index(clean[o])] for o in pick]
        x = raw.get_data(picks=pick) * 1e6                      # volts -> microvolts
        fs_in = raw.info["sfreq"]
        X = _prep(x, fs_in)
        scale = CFG.eeg.fs / fs_in
        cues, labels, rest = [], [], []
        for a in raw.annotations:
            on = int(round(a["onset"] * fs_in * scale))
            dur = int(round(a["duration"] * fs_in * scale))
            if a["description"] == "T1":
                cues.append(on); labels.append(0)
            elif a["description"] == "T2":
                cues.append(on); labels.append(1)
            elif a["description"] == "T0" and dur >= int(CFG.eeg.win_s * CFG.eeg.fs):
                rest.append((on, min(on + dur, X.shape[1])))
        out.append(Run(X=X, cues=np.array(cues, int), labels=np.array(labels, int), rest=rest))
    return Session(subject=f"S{subject:03d}", name="+".join(f"R{r:02d}" for r in runs),
                   runs=out, ch_names=names)


# --------------------------------------------------------------------------- windows
def _cut(X: np.ndarray, starts) -> np.ndarray:
    W = int(CFG.eeg.win_s * CFG.eeg.fs)
    starts = [s for s in starts if 0 <= s and s + W <= X.shape[1]]
    if not starts:
        return np.zeros((0, X.shape[0], W), np.float32)
    return np.stack([X[:, s:s + W] for s in starts]).astype(np.float32)


def training_windows(sess: Session, run_ids=None, rest_per_trial: int = 4, seed: int = 0):
    """Windows for training/calibration.

    Returns X (n, C, W), y (n,) with 0=left, 1=right, 2=rest, and group ids (one per trial /
    rest segment) so that train/validation splits never share overlapping windows.
    """
    fs, step = CFG.eeg.fs, int(CFG.eeg.step_s * CFG.eeg.fs)
    rng = np.random.default_rng(seed)
    Xs, ys, gs = [], [], []
    gid = 0
    for ri, run in enumerate(sess.runs):
        if run_ids is not None and ri not in run_ids:
            continue
        a, b = int(CFG.eeg.mi_train_start * fs), int(CFG.eeg.mi_train_end * fs)
        for cue, lab in zip(run.cues, run.labels):
            w = _cut(run.X, range(cue + a, cue + b + 1, step))
            Xs.append(w); ys.append(np.full(len(w), lab)); gs.append(np.full(len(w), gid)); gid += 1
        W = int(CFG.eeg.win_s * fs)
        for s, e in run.rest:
            starts = list(range(s, e - W + 1, step))
            if len(starts) > rest_per_trial:
                starts = sorted(rng.choice(starts, rest_per_trial, replace=False))
            w = _cut(run.X, starts)
            Xs.append(w); ys.append(np.full(len(w), 2)); gs.append(np.full(len(w), gid)); gid += 1
    return np.concatenate(Xs), np.concatenate(ys).astype(int), np.concatenate(gs)


def stream_windows(run: Run, cue: int) -> tuple[np.ndarray, np.ndarray]:
    """The windows a real-time decoder would see while this MI trial unfolds.

    The first window ends 0.5 s *before* the cue (pure rest), the last one ends 4 s after it
    (end of imagery): one window every 0.25 s, 19 in total. So the stream includes the
    realistic ramp from "not yet imagining" to "imagining". Returns the windows and the time
    at which each window ends, relative to the cue (s).
    """
    fs, step = CFG.eeg.fs, int(CFG.eeg.step_s * CFG.eeg.fs)
    W = int(CFG.eeg.win_s * fs)
    first = cue - int(0.5 * fs) - W
    last = cue + int(CFG.eeg.mi_train_end * fs)
    starts = [s for s in range(first, last + 1, step) if s >= 0 and s + W <= run.X.shape[1]]
    w = _cut(run.X, starts)
    t = (np.array(starts, float) + W - cue) / fs
    return w, t


def rest_stream_windows(run: Run, seg) -> np.ndarray:
    fs, step = CFG.eeg.fs, int(CFG.eeg.step_s * CFG.eeg.fs)
    W = int(CFG.eeg.win_s * fs)
    s, e = seg
    return _cut(run.X, range(s, e - W + 1, step))


# --------------------------------------------------------------------------- alignment
def ea_matrix(X: np.ndarray) -> np.ndarray:
    """Euclidean Alignment (He & Wu 2020): R^-1/2 of the mean window covariance.

    Multiplying every window by this matrix makes each person/session's average covariance
    the identity, which removes much of the person-to-person and day-to-day shift.
    """
    C = np.einsum("nct,ndt->cd", X.astype(np.float64), X.astype(np.float64)) / (X.shape[0] * X.shape[2])
    C += 1e-6 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    vals, vecs = np.linalg.eigh(C)
    return (vecs @ np.diag(vals ** -0.5) @ vecs.T).astype(np.float32)


def apply_ea(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.einsum("cd,ndt->nct", M, X).astype(np.float32)
