"""Fuse what the camera sees with what the brain says, and set the chair's speed.

At a junction vision reports the branches it sees, b in {L, S, R}, each with a confidence
v_b. The user's intention is one of them. The decoder gives, every 0.25 s, calibrated
probabilities p(left), p(right), p(rest) for the last 2 s of EEG.

Model (a tiny hidden-Markov "change-point" model per branch):
  * S (straight) = the user just keeps resting: every window should look like rest.
  * L (left)     = the user rests until some unknown moment, then imagines the left hand.
  * R (right)    = same with the right hand.
  The unknown start moment has a constant chance `hazard` per step. Because L and R also
  explain the calm windows *before* the command, riding along calmly is not evidence against
  turning; only the windows after the command starts are.

  Each window enters as a scaled likelihood e_c = p(c|window) / prior(c), raised to `lambda`
  (< 1, because neighbouring windows overlap and are not independent):
      S :  logP_S   += lambda * log e_rest
      L :  pre  <- pre + log(1-h) + lambda * log e_rest
           on   <- logsumexp(on, pre_old + log h) + lambda * log e_left
           logP_L = logsumexp(pre, on)
  posterior_b  proportional to  v_b^alpha * P(windows | b)

Decision: a turn is committed as soon as its posterior passes `commit_p`. Straight is the
default, so it is only locked in during the last `commit_s_within` metres.
Speed: the less sure, the slower; never faster than what still allows stopping before the
junction; slower again if vision sees an obstacle ahead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import BRANCHES
from .config import CFG, FusionConfig, MotionConfig

_CLS = {"L": 0, "R": 1, "S": 2}


def _lse(a, b):
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


@dataclass
class BranchFusion:
    vision: dict                       # branch -> vision confidence, e.g. {"L": .8, "S": .9}
    class_prior: np.ndarray            # decoder's training class frequencies (3,)
    cfg: FusionConfig = field(default_factory=lambda: CFG.fusion)
    use_vision: bool = True
    habit: dict | None = None          # optional: branch -> how often this user chose it here
    min_vision: float = 0.15           # below this, vision says "no branch here"

    def __post_init__(self):
        # every turn branch keeps its own evidence even while vision cannot see it, so a
        # doorway that only becomes visible late in the approach starts with the right score
        self.logS = 0.0
        self.pre = {b: 0.0 for b in BRANCHES if b != "S"}
        self.on = {b: -np.inf for b in BRANCHES if b != "S"}
        self.n = 0
        self.committed: str | None = None
        self.set_vision(self.vision)

    def set_vision(self, vision: dict):
        """New camera reading (the chair keeps looking while it approaches)."""
        self.vision = dict(vision)
        self.branches = [b for b in BRANCHES if self.vision.get(b, 0) >= self.min_vision] or ["S"]
        v = np.array([max(self.vision.get(b, 0), 1e-3) for b in self.branches])
        self.log_prior = self.cfg.vision_weight * np.log(v) if self.use_vision else np.zeros(len(v))
        if self.habit and self.cfg.habit_weight > 0:
            h = np.array([self.habit.get(b, 1.0) for b in self.branches], float)
            self.log_prior += self.cfg.habit_weight * np.log(h / h.sum())

    def update(self, p_eeg: np.ndarray, dist: float = 0.0, gate=None) -> np.ndarray:
        """Add one decoder output (dist = metres left to the junction)."""
        lam, h = self.cfg.evidence_scale, self.cfg.hazard
        le = lam * (np.log(np.clip(p_eeg, 1e-6, 1)) - np.log(self.class_prior))
        if gate is not None and gate.sum() > 1:
            le = le * 0.0                              # conformal set unsure -> no evidence
        self.logS += le[2]
        for b in self.pre:
            pre_old = self.pre[b]
            self.pre[b] = pre_old + np.log1p(-h) + le[2]
            self.on[b] = _lse(self.on[b], pre_old + np.log(h)) + le[_CLS[b]]
        self.n += 1
        post = self.posterior()
        if self.committed is None and post.max() >= self.cfg.commit_p:
            b = self.branches[int(post.argmax())]
            if b != "S" or dist <= self.cfg.commit_s_within:
                self.committed = b
        return post

    def loglik(self) -> np.ndarray:
        return np.array([self.logS if b == "S" else _lse(self.pre[b], self.on[b])
                         for b in self.branches])

    def posterior(self) -> np.ndarray:
        s = self.log_prior + self.loglik()
        s = np.exp(s - s.max())
        return s / s.sum()

    def best(self) -> str:
        return self.branches[int(self.posterior().argmax())]

    def default(self) -> str:
        """Safe fallback when the user gives no clear command: keep straight if possible."""
        return "S" if "S" in self.branches else self.best()


def confidence(post: np.ndarray, commit_p: float) -> float:
    """0 = no better than guessing among the branches, 1 = at the commit threshold."""
    k = len(post)
    if k <= 1:
        return 1.0
    return float(np.clip((post.max() - 1 / k) / (commit_p - 1 / k), 0, 1))


def speed(post: np.ndarray, committed: bool, dist: float, obstacle: float = 0.0,
          m: MotionConfig = CFG.motion, commit_p: float | None = None,
          pace: bool = True) -> float:
    """Speed command (m/s): the less sure, the slower; never too fast to stop in time."""
    commit_p = CFG.fusion.commit_p if commit_p is None else commit_p
    if committed:
        v = m.v_cruise
    else:
        c = confidence(post, commit_p) if pace else 1.0
        v = m.v_cruise * (m.v_min_factor + (1 - m.v_min_factor) * c)
        v = min(v, float(np.sqrt(2 * m.a_brake * max(dist - m.d_safe, 0.0))))
    return v * (1.0 - 0.6 * float(np.clip(obstacle, 0, 1)))   # local planner steers around it
