"""EEG decoder that outputs *calibrated* probabilities.

EEGNet (Lawhern et al. 2018) is a small CNN made for EEG: a temporal convolution (learns
frequency filters), a depthwise spatial convolution (learns CSP-like spatial filters per
frequency) and a separable convolution. ~2-3k parameters, trains on a laptop CPU.

On top of it:
  * temperature scaling (Guo et al. 2017): one number T that fixes over-confidence, fitted on
    held-out calibration windows. After it, "80% sure" really means right ~80% of the time.
  * split conformal prediction: from the same held-out windows we get a threshold so the
    prediction *set* contains the true class >= 90% of the time. Set {left} = confident,
    set {left, rest} = not sure.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG


class EEGNet(nn.Module):
    def __init__(self, n_ch: int, n_t: int, n_cls: int = 3, F1: int = 8, D: int = 2,
                 F2: int = 16, k: int = 64, drop: float = 0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n_feat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_t))).numel()
        self.head = nn.Linear(n_feat, n_cls)

    def forward(self, x):                     # x: (batch, channels, time)
        z = self.block2(self.block1(x.unsqueeze(1)))
        return self.head(z.flatten(1))


@dataclass
class CalibratedDecoder:
    net: EEGNet
    ea: np.ndarray | None           # Euclidean-alignment matrix for the *current* session
    temperature: float = 1.0
    q_hat: float = 1.0              # conformal threshold on (1 - p_true)
    class_prior: np.ndarray | None = None

    @torch.no_grad()
    def logits(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        if self.ea is not None:
            X = np.einsum("cd,ndt->nct", self.ea, X)
        out = []
        for i in range(0, len(X), 512):
            out.append(self.net(torch.from_numpy(np.ascontiguousarray(X[i:i + 512], np.float32))).numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))

    def proba(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        z = self.logits(X) / (self.temperature if calibrated else 1.0)
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def conformal_set(self, p: np.ndarray) -> np.ndarray:
        """Boolean (n, 3): class c is in the set if 1 - p_c <= q_hat."""
        return (1.0 - p) <= self.q_hat


# --------------------------------------------------------------------------- training
def _split_groups(groups, fracs=(0.7, 0.1, 0.2), seed=0):
    rng = np.random.default_rng(seed)
    g = np.unique(groups)
    rng.shuffle(g)
    n1, n2 = int(fracs[0] * len(g)), int((fracs[0] + fracs[1]) * len(g))
    return (np.isin(groups, g[:n1]), np.isin(groups, g[n1:n2]), np.isin(groups, g[n2:]))


def train_eegnet(X, y, groups, n_cls=3, cfg=CFG.train, val_mask=None, train_mask=None,
                 verbose=False) -> EEGNet:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if train_mask is None:
        train_mask, val_mask, _ = _split_groups(groups, (0.85, 0.15, 0.0), cfg.seed)
    net = EEGNet(X.shape[1], X.shape[2], n_cls, drop=cfg.dropout, k=CFG.eeg.fs // 2)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(X[train_mask]), torch.from_numpy(y[train_mask])
    Xv, yv = torch.from_numpy(X[val_mask]), torch.from_numpy(y[val_mask])
    counts = np.bincount(y[train_mask], minlength=n_cls).astype(np.float32)
    w = torch.from_numpy(counts.sum() / (n_cls * np.maximum(counts, 1)))
    best, best_loss, bad = None, np.inf, 0
    for ep in range(cfg.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), cfg.batch):
            idx = perm[i:i + cfg.batch]
            xb = Xt[idx]
            # light augmentation: random amplitude scaling + small time shift
            xb = xb * (1 + 0.1 * torch.randn(len(xb), 1, 1))
            xb = torch.roll(xb, int(np.random.randint(-8, 9)), dims=2)
            loss = F.cross_entropy(net(xb), yt[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(Xv), yv, weight=w).item() if len(Xv) else 0.0
        if verbose:
            print(f"    epoch {ep:3d} val_loss {vl:.3f}")
        if vl < best_loss - 1e-4:
            best_loss, best, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best is not None:
        net.load_state_dict(best)
    return net


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = torch.from_numpy(logits.astype(np.float32))
    t = torch.from_numpy(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / logT.exp(), t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(np.clip(logT.exp().item(), 0.05, 20.0))


def fit_conformal(p: np.ndarray, y: np.ndarray, alpha: float) -> float:
    scores = 1.0 - p[np.arange(len(y)), y]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


# --------------------------------------------------------------------------- metrics
def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            rows.append((float(conf[m].mean()), float((pred[m] == y[m]).mean()), int(m.sum())))
    return rows


def summarize(p: np.ndarray, y: np.ndarray, dec: CalibratedDecoder | None = None) -> dict:
    out = {"acc": float((p.argmax(1) == y).mean()),
           # true left-vs-right accuracy (2-way, chance 0.5) on the imagery windows
           "acc_lr": float((p[y < 2][:, :2].argmax(1) == y[y < 2]).mean()) if (y < 2).any() else np.nan,
           # stricter: imagery windows correct in the 3-way choice (a "rest" answer counts as wrong)
           "acc_mi3": float((p[y < 2].argmax(1) == y[y < 2]).mean()) if (y < 2).any() else np.nan,
           "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()),
           "ece": ece(p, y), "n": int(len(y))}
    if dec is not None:
        s = dec.conformal_set(p)
        out["coverage"] = float(s[np.arange(len(y)), y].mean())
        out["singleton_rate"] = float((s.sum(1) == 1).mean())
    return out
