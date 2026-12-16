"""All models trained for the robotic arm, used as a prompted 4-command decoder for the wheelchair.

The arm's models know four imagined movements (left hand, right hand, feet, tongue). They were trained on whole
trials, always cut at the same place around the cue, and they only work on windows cut the same way: for A03,
TCFormer is right in 95 % of trials at cue + 4.0 s but 59 % when the window ends half a second earlier. So they
cannot listen all the time. The chair PROMPTS the user ("now"), the user imagines for 4 s, and every model votes
on that one window, exactly as in training.

The models always answer with one of the four, even if the user did nothing. A small extra layer (rest layer)
therefore judges from how strongly the models respond whether the user imagined anything at all. It and the
temperatures are fitted on run 1 of day 2 (48 trials, 6 minutes: a daily calibration); runs 2 to 6 are for use.

Output order everywhere: CLASSES5 = left, right, rest, feet, tongue.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.signal import butter, sosfilt
from scipy.special import logsumexp, softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "eeg" / "bnci2014_001"
WEIGHTS = ROOT / "outputs" / "arm_models"
FS, WIN = 250, 1125                                   # 4.5 s, what the networks were trained on
CLASSES5 = ("left", "right", "rest", "feet", "tongue")
TO5 = np.array([0, 1, 3, 4])                          # the data's label 0..3 -> index in CLASSES5
REST = 2
MODELS = ("CSP+LDA", "EEGNet", "ShallowConvNet", "EEGTCNet", "ATCNet", "TCFormer")
TEST_RUNS = range(1, 6)                               # run 1 (index 0) is the daily calibration


def load_runs(subject: str, day: str):
    """[(X (22, T) raw EEG at 250 Hz, trial starts, labels 0..3)] for the six runs with trials."""
    a = sio.loadmat(DATA / f"{subject}{day}.mat")["data"]
    runs = []
    for i in range(a.size):
        r = a[0, i][0, 0]
        if r[1].size:
            runs.append((r[0][:, :22].T.astype(np.float32), r[1].ravel().astype(int), r[2].ravel().astype(int) - 1))
    return runs


def trial_window(X, start, end_s=4.0):
    """(22, 1125): the 4.5 s ending end_s after the cue (cue = trial start + 2 s). None if cut off.

    end_s = 4.0 is the imagery as in training; end_s = 0.0 is the pause before the cue, i.e. real rest
    (its first 0.5 s or so still belongs to the end of the previous trial)."""
    e = int(start + (2 + end_s) * FS)
    return X[:, e - WIN:e] if e >= WIN and e <= X.shape[1] else None


class CSPLDA:
    """The arm's classical baseline: one-vs-rest CSP (4 filters per class), log-variance, shrinkage LDA; 8-30 Hz."""
    SOS = butter(4, (8, 30), btype="band", fs=FS, output="sos")

    def prep(self, w):
        return sosfilt(self.SOS, w - w[:, :, :1], axis=2)[:, :, WIN - 1000:].astype(np.float64)

    def fit(self, w, y):
        x = self.prep(w)
        c = np.einsum("nct,ndt->ncd", x, x)
        c /= np.trace(c, axis1=1, axis2=2)[:, None, None]
        f = []
        for k in range(4):
            a, b = c[y == k].mean(0), c[y != k].mean(0)
            _, v = eigh(a, a + b + 1e-6 * np.eye(22))
            f.append(v[:, [0, 1, -2, -1]].T)
        self.f = np.concatenate(f)
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(self.feat(x), y)
        return self

    def feat(self, x):
        v = np.einsum("fc,nct->nft", self.f, x).var(2)
        return np.log(v / v.sum(1, keepdims=True))

    def scores(self, w):
        return self.lda.decision_function(self.feat(self.prep(w)))


def response(scores: dict):
    """How strongly each model responds: overall score level and lead of the best class. (n, 2 x models)."""
    f = []
    for v in scores.values():
        top = np.sort(v, 1)
        f += [logsumexp(v, 1), top[:, -1] - top[:, -2]]
    return np.stack(f, 1)


class Calibration:
    """Temperature per model + rest layer, from the scores of calibration trials and calibration pauses."""

    def fit(self, mi: dict, y: np.ndarray, rest: dict):
        self.T = {}
        for m, v in mi.items():
            nll = lambda t: -np.log(softmax(v / t, 1)[np.arange(len(y)), y] + 1e-9).mean()      # noqa: B023, E731
            self.T[m] = float(minimize_scalar(nll, bounds=(0.3, 10), method="bounded").x)
        a, b = response(mi), response(rest)
        self.rest = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000)).fit(
            np.concatenate([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])
        return self

    def proba(self, scores: dict):
        """(n, 5) combined probabilities and {model: (n, 4)} votes. Combined = average of the models."""
        votes = {m: softmax(v / self.T[m], 1) for m, v in scores.items()}
        r = self.rest.predict_proba(response(scores))[:, 1]
        p = np.empty((len(r), 5))
        p[:, TO5] = np.mean(list(votes.values()), 0) * (1 - r)[:, None]
        p[:, REST] = r
        return p, votes


class ArmDecoder:
    """One user's arm models: scores(windows) -> raw scores per model; proba(windows) -> probabilities and votes."""

    def __init__(self, subject: str, models=MODELS, threads: int = 2):
        import torch

        from .nets import BUILDERS
        torch.set_num_threads(threads)
        self.torch, self.subject, self.names = torch, subject, tuple(models)
        runs = load_runs(subject, "T")
        x = np.stack([X[:, t + 375:t + 1500] for X, ts, _ in runs for t in ts])      # cue - 0.5 s .. cue + 4 s
        y = np.concatenate([r[2] for r in runs])
        self.mu, self.sd = x.mean(0), x.std(0)                                       # as trained: per channel and time
        self.mu_tc = x[:, :, 125:].mean((0, 2))[:, None]                             # TCFormer: per channel
        self.sd_tc = x[:, :, 125:].std((0, 2))[:, None]
        self.nets = {}
        for m in self.names:
            if m == "CSP+LDA":
                self.nets[m] = CSPLDA().fit(x, y)
            else:
                net = BUILDERS[m]()
                net.load_state_dict(torch.load(WEIGHTS / m / f"{subject}.pt", map_location="cpu", weights_only=True))
                self.nets[m] = net.eval()
        self.cal = None

    def scores(self, w: np.ndarray) -> dict:
        """w (n, 22, 1125) raw EEG -> {model: (n, 4)}."""
        torch, out = self.torch, {}
        full = torch.from_numpy(((w - self.mu) / self.sd).astype(np.float32))
        tc = torch.from_numpy(((w[:, :, 125:] - self.mu_tc) / self.sd_tc).astype(np.float32))
        with torch.inference_mode():
            for m, net in self.nets.items():
                out[m] = net.scores(w) if m == "CSP+LDA" else net(tc if m == "TCFormer" else full).numpy()
        return out

    def calibrate(self):
        X, ts, ys = load_runs(self.subject, "E")[0]
        ok = [(trial_window(X, t), trial_window(X, t, 0.0), lab) for t, lab in zip(ts, ys)]
        mi = [(w, lab) for w, _, lab in ok if w is not None]
        self.cal = Calibration().fit(self.scores(np.stack([w for w, _ in mi])), np.array([lab for _, lab in mi]),
                                     self.scores(np.stack([r for _, r, _ in ok if r is not None])))
        return self

    def proba(self, w: np.ndarray):
        return self.cal.proba(self.scores(w))
