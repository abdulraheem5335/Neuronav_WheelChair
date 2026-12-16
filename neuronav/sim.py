"""Route simulator and baselines. Every virtual user is driven by *real* decoder outputs.

A route is a hospital corridor with several junctions. At each junction vision reports the
branches it sees (with confidences) and the user wants one of them. The user's brain signal
is replayed from the held-out day-2 recordings of one real person: rest pauses while they
just ride along, and a real left- or right-hand imagery trial once they decide to turn.

Methods compared (same routes, same EEG trials, same random seeds):
  direct        classic MI steering, no vision: a confident left/right window turns the chair
                immediately. Too early = into the wall, too late = missed junction.
  vanacker      context filtering (Vanacker 2007): one EEG window x vision, read when the chair
                reaches the junction. No accumulation, constant speed.
  stop_decide   stop at the junction, then accumulate evidence until sure (Perrin 2010 /
                Heskebeck 2024 style).
  ours          accumulate from the moment the junction is seen, vision prior, speed follows
                confidence, stop only if still unsure at the junction.
  ours_raw      ours without temperature calibration          (ablation)
  ours_day2     ours re-calibrated on day 2's first run       (ablation)
  ours_novision ours without the vision prior                 (ablation)
  ours_nopace   ours at constant speed until it must stop     (ablation)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import BRANCHES
from .config import CFG
from .fusion import BranchFusion, speed

METHODS = ["direct", "vanacker", "stop_decide", "ours",
           "ours_raw", "ours_day2", "ours_novision", "ours_nopace"]


@dataclass
class Junction:
    dist: float          # metres from the previous junction
    branches: tuple      # true branches, e.g. ("L", "S")
    vision: dict         # what vision reports, branch -> confidence
    target: str          # what the user wants


def make_route(rng: np.random.Generator, n: int = 6) -> list[Junction]:
    kinds = [("L", "R"), ("L", "S", "R"), ("L", "S"), ("S", "R")]
    route = []
    for _ in range(n):
        br = kinds[rng.choice(4, p=[0.2, 0.2, 0.3, 0.3])]
        vis = {b: float(rng.uniform(0.3, 0.97)) for b in br}           # real branches
        for b in BRANCHES:                                              # occasional false branch
            if b not in vis and rng.random() < 0.1:
                vis[b] = float(rng.uniform(0.15, 0.35))
        if "S" in br and rng.random() < 0.4:
            target = "S"
        else:
            target = str(rng.choice([b for b in br if b != "S"]))
        route.append(Junction(float(rng.uniform(10, 25)), br, vis, target))
    return route


class VirtualUser:
    """Replays one real person's held-out decoder outputs as a continuous 4 Hz stream."""

    def __init__(self, streams: dict, key: str, rng: np.random.Generator):
        self.mi = streams[f"mi_{key}"]                 # (trials, 19, 3)
        self.lab = streams["mi_lab"]
        self.rest = [r for r in streams[f"rest_{key}"] if len(r)]
        self.rng = rng
        self.mode, self.buf = "rest", []

    def start_mi(self, cls: int):
        self.mode, self.cls = "mi", cls
        trial = self.rng.choice(np.where(self.lab == cls)[0])
        self.buf = list(self.mi[trial])                # starts 0.5 s before imagery onset

    def stop_mi(self):
        self.mode, self.buf = "rest", []

    def next(self) -> np.ndarray:
        if not self.buf:
            if self.mode == "mi":                      # keep imagining: continue with another trial
                trial = self.rng.choice(np.where(self.lab == self.cls)[0])
                self.buf = list(self.mi[trial][4:])    # skip the pre-onset part
            else:
                self.buf = list(self.rest[self.rng.integers(len(self.rest))])
        return self.buf.pop(0)


def _cls(b):
    return {"L": 0, "R": 1, "S": 2}[b]


def run_junction(method: str, j: Junction, user: VirtualUser, prior: np.ndarray, rng):
    m, f = CFG.motion, CFG.fusion
    dt = m.dt
    d, t, wait, stops = j.dist, 0.0, 0.0, 0
    committed, choice, t_commit, d_commit = False, None, None, None
    seen_t, mi_on, collided, timeout = None, False, False, False
    fusion = BranchFusion(j.vision, prior, use_vision=(method != "ours_novision"))
    want_mi = j.target != "S"
    stopped_prev = False
    dwell, last_c = 0, None
    # users who must time their own command start somewhere 1.5-4 m before the junction
    j_start = float(user.rng.uniform(1.5, 4.0))
    trace = []
    while True:
        if d <= m.perception_range and seen_t is None:
            seen_t = t
        # --- the user decides when to start imagining
        if want_mi and not mi_on and not committed:
            if method == "direct":
                start = d <= j_start                   # user times the command themselves
            elif method == "stop_decide":
                start = wait >= m.reaction_s           # starts once the chair has stopped and asks
            elif method == "vanacker":
                start = d <= j_start                   # must be imagining when the chair arrives
            else:
                start = seen_t is not None and t - seen_t >= m.reaction_s
            if start:
                user.start_mi(_cls(j.target)); mi_on = True
        p = user.next()
        post = np.ones(1)

        if method == "direct":
            v = m.v_cruise
            c = int(np.argmax(p[:2])) if p[:2].max() >= 0.6 else None
            dwell = dwell + 1 if (c is not None and c == last_c) else (1 if c is not None else 0)
            last_c = c
            cmd = c if dwell >= 3 else None            # 3 confident windows in a row (0.75 s)
            if cmd is not None and not committed:
                if d > 1.5:                            # too early: turns into a wall / door frame
                    collided = True
                    committed, choice = True, "LR"[cmd]
                    t_commit, d_commit = t, d
                elif d >= -0.5:
                    committed, choice = True, "LR"[cmd]
                    t_commit, d_commit = t, d
            if d < -0.5 and not committed:
                committed, choice, t_commit, d_commit = True, "S", t, d
        elif method == "vanacker":
            v = m.v_cruise
            if d <= 0 and not committed:
                fusion.cfg = f
                idx = [_cls(b) for b in fusion.branches]
                s = np.log(np.array([j.vision[b] for b in fusion.branches])) + \
                    np.log(np.clip(p[idx], 1e-6, 1)) - np.log(prior[idx])
                choice = fusion.branches[int(np.argmax(s))]
                committed, t_commit, d_commit = True, t, d
        else:
            if method == "stop_decide":            # the chair stops and asks; listen after reaction
                active = d <= m.d_safe + 1e-6 and wait >= m.reaction_s
            else:
                active = seen_t is not None
            if active and not committed:
                post = fusion.update(p, dist=d)
                if fusion.committed:
                    committed, choice, t_commit, d_commit = True, fusion.committed, t, d
            elif seen_t is not None:
                post = fusion.posterior()
            if method == "stop_decide":
                v = m.v_cruise if committed else min(m.v_cruise, np.sqrt(2 * m.a_brake * max(d - m.d_safe, 0)))
            else:
                v = speed(post, committed, d, pace=(method != "ours_nopace"))
            if not committed and d <= m.d_safe + 1e-6:
                v = 0.0
                wait += dt
                if wait > m.wait_timeout_s:
                    committed, choice, t_commit, d_commit = True, fusion.default(), t, d
                    timeout = True
        if v == 0.0 and not stopped_prev:
            stops += 1
        stopped_prev = v == 0.0
        trace.append((t, d, v, post.max() if len(post) else 1.0, int(mi_on)))
        d -= v * dt
        t += dt
        if committed and d <= -0.5:
            break
        if t > 120:
            committed, choice = True, choice or "S"
            break
    user.stop_mi()
    correct = (choice == j.target) and not collided
    return dict(correct=bool(correct), choice=choice, target=j.target, time=t, stops=stops,
                wait=wait, collided=collided, timeout=timeout,
                decided_before_m=(d_commit if d_commit is not None else np.nan),
                n_branches=len(j.branches), trace=trace)


def run_route(method: str, route: list, streams: dict, prior: np.ndarray, seed: int) -> dict:
    # default: calibrated on day 1 only (no labelled data needed on the day of use)
    key = {"ours_raw": "raw", "ours_day2": "cal"}.get(method, "calT")
    user = VirtualUser(streams, key, np.random.default_rng(seed))
    res = [run_junction(method, j, user, prior, None) for j in route]
    return dict(
        success=all(r["correct"] for r in res),
        junction_acc=float(np.mean([r["correct"] for r in res])),
        time=float(sum(r["time"] for r in res)),
        length=float(sum(j.dist for j in route)),
        stops=int(sum(r["stops"] for r in res)),
        wait=float(sum(r["wait"] for r in res)),
        collisions=int(sum(r["collided"] for r in res)),
        timeouts=int(sum(r["timeout"] for r in res)),
        decided_before_m=float(np.nanmean([r["decided_before_m"] for r in res])),
        junctions=res)
