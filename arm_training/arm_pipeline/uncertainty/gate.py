"""Uncertainty-aware command gate: the default action is HOLD; motion must be earned.

A class is issued only if, for the latest window,
  max probability >= tau  AND  normalised entropy <= eta
AND the same class passed those tests in at least k of the last n windows,
AND the refractory period since the last issued command has elapsed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class GateConfig:
    tau: float = 0.6
    eta: float = 0.7
    k: int = 3
    n: int = 4
    refractory_s: float = 0.75
    enabled: bool = True   # False = issue argmax every window (for gate on/off comparisons)


@dataclass
class GateDecision:
    t: float
    cls: int
    p_max: float
    entropy: float
    issued: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def recommend_tau(val_probs: np.ndarray, val_y: np.ndarray, target_precision: float = 0.85,
                  min_coverage: float = 0.15) -> dict:
    """Pick tau on the VALIDATION set: the smallest threshold whose accepted windows reach the
    target precision while keeping at least `min_coverage` of windows. Never uses test data.

    Falls back to the threshold with the best precision among those meeting min_coverage.
    """
    conf = val_probs.max(1)
    correct = val_probs.argmax(1) == val_y
    rows = []
    for tau in np.round(np.arange(0.3, 0.96, 0.01), 2):
        acc_mask = conf >= tau
        cov = float(acc_mask.mean())
        prec = float(correct[acc_mask].mean()) if acc_mask.any() else float("nan")
        rows.append((float(tau), prec, cov))
    ok = [r for r in rows if r[2] >= min_coverage and r[1] >= target_precision]
    if ok:
        tau, prec, cov = ok[0]
        how = "smallest tau reaching target precision"
    elif cand := [r for r in rows if r[2] >= min_coverage and not np.isnan(r[1])]:
        tau, prec, cov = max(cand, key=lambda r: r[1])
        how = "target not reachable; best precision with enough coverage"
    else:  # model is almost never confident (e.g. barely trained): lowest threshold, flagged
        tau, prec, cov = rows[0]
        how = "model rarely confident; no threshold keeps enough windows"
    return {"tau": tau, "val_precision": prec, "val_coverage": cov, "target_precision": target_precision,
            "method": how, "curve": [{"tau": t, "precision": p, "coverage": c} for t, p, c in rows]}


class CommandGate:
    def __init__(self, cfg: GateConfig | None = None):
        self.cfg = cfg or GateConfig()
        self.history: deque[int | None] = deque(maxlen=self.cfg.n)
        self.last_issue_t = -np.inf

    def reset(self) -> None:
        self.history = deque(maxlen=self.cfg.n)
        self.last_issue_t = -np.inf

    def update(self, probs: np.ndarray, entropy: float, t: float) -> GateDecision:
        c = self.cfg
        cls = int(np.argmax(probs))
        p_max = float(probs[cls])
        if self.history.maxlen != c.n:
            self.history = deque(self.history, maxlen=c.n)
        if not c.enabled:
            ok = t - self.last_issue_t >= c.refractory_s
            if ok:
                self.last_issue_t = t
            return GateDecision(t, cls, p_max, entropy, ok, "gate off" if ok else "refractory")
        confident = p_max >= c.tau and entropy <= c.eta
        self.history.append(cls if confident else None)
        if not confident:
            reason = "low confidence" if p_max < c.tau else "high uncertainty"
            return GateDecision(t, cls, p_max, entropy, False, reason)
        if sum(h == cls for h in self.history) < c.k:
            return GateDecision(t, cls, p_max, entropy, False, "not yet consistent")
        if t - self.last_issue_t < c.refractory_s:
            return GateDecision(t, cls, p_max, entropy, False, "refractory")
        self.last_issue_t = t
        return GateDecision(t, cls, p_max, entropy, True, "issued")
