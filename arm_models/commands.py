"""From the models' votes to wheelchair commands: what is issued, what is withheld, and why.

  imagined      parked       junction ahead
  feet          GO           GO STRAIGHT
  left hand     -            TURN LEFT
  right hand    -            TURN RIGHT
  tongue        -            STOP
  (nothing)     the chair waits: no command, no new movement

One decision (start, or one junction) can take several prompts: their evidence is added up (with some
forgetting, because the user may change their mind). The camera decides which turns are possible.
Physical safety (laser stop, signal-loss stop) is separate and always on.
"""
from __future__ import annotations

import numpy as np

CLASSES5 = ("left", "right", "rest", "feet", "tongue")
IMAGINED = {"left": "left hand", "right": "right hand", "rest": "nothing", "feet": "feet", "tongue": "tongue"}
PARKED = {"feet": "GO"}
JUNCTION = {"left": "TURN LEFT", "right": "TURN RIGHT", "feet": "GO STRAIGHT", "tongue": "STOP"}
BRANCH = {"left": "L", "right": "R", "feet": "S"}
THRESHOLD = 0.70            # probability needed to issue a command (chosen offline: evaluate.py)
FORGET = 0.10               # chance per prompt that the user changed their mind
SEEN = 0.30                 # the camera must be at least this sure that a path exists


class CommandGate:
    def __init__(self, threshold: float = THRESHOLD):
        self.threshold = threshold
        self.reset()

    def reset(self):
        """A new decision: forget the evidence of the last one."""
        self.ev = np.full(5, 0.2)
        self.n = 0

    def add(self, p5):
        """The result of one prompt (probabilities in CLASSES5 order)."""
        e = (1 - FORGET) * self.ev + FORGET / 5
        e = e * np.clip(p5, 1e-3, 1) / np.array([0.125, 0.125, 0.5, 0.125, 0.125])     # rest layer: 50/50 prior
        self.ev = e / e.sum()
        self.n += 1

    @staticmethod
    def prior(state: str, paths: dict | None, near: bool):
        """What makes sense now. paths: camera confidence for L, S, R. Far away the camera cannot rule a turn out."""
        if state == "parked":
            return np.array([0.03, 0.03, 0.31, 0.60, 0.03])
        floor = 0.05 if near else 0.30
        l, s, r = (max(float((paths or {}).get(b, 0.0)), floor) for b in "LSR")
        k = 0.65 / (l + s + r)
        return np.array([k * l, k * r, 0.25, k * s, 0.10])

    def posterior(self, state, paths=None, near=True):
        p = self.ev * self.prior(state, paths, near)
        return p / p.sum()

    def decide(self, state: str, paths: dict | None = None, near: bool = True) -> dict:
        """{"heard", "p", "command" or None, "issued", "reason"}"""
        post = self.posterior(state, paths, near)
        i = int(post.argmax())
        heard, p = CLASSES5[i], float(post[i])
        cmd = (PARKED if state == "parked" else JUNCTION).get(heard)
        out = dict(heard=heard, p=round(p, 3), command=cmd, issued=False, posterior=[round(float(x), 3) for x in post])
        if heard == "rest":
            out["reason"] = "no imagined movement detected"
        elif cmd is None:
            out["reason"] = "the chair is parked: only feet (GO) counts"
        elif p < self.threshold:
            out["reason"] = f"not sure enough ({int(100 * p)}%, needs {self.threshold:.0%})"
        elif state != "parked" and heard in BRANCH and float((paths or {}).get(BRANCH[heard], 0.0)) < SEEN:
            out["reason"] = "the camera sees no path there" + ("" if near else " yet")
        else:
            out.update(issued=True, reason=f"{p:.0%} sure after {self.n} prompt{'s' if self.n != 1 else ''}")
        return out
