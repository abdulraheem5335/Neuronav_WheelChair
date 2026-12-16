"""Offline test of the arm models as prompted wheelchair commands (day 2, runs 2 to 6, nine people).

  python -m arm_models.evaluate          first time about 15 min (scores every window), then about 1 min
  -> outputs/arm_models/windows/A0x.npz  raw scores of every model on windows ending -0.5 .. 4 s from the cue
     outputs/arm_models/evaluation.json  timing, accuracy, rest detection, decisions per user and model
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .commands import CommandGate
from .decoders import FS, MODELS, WEIGHTS, WIN, ArmDecoder, Calibration, load_runs

USERS = [f"A0{i}" for i in range(1, 10)]
ENDS = np.arange(-0.5, 4.01, 0.25)
K_REST, K_MI = 2, 18                                    # window ends 0.0 s and 4.0 s after the cue
THETAS = (0.6, 0.7, 0.8, 0.9, 0.95)
CMD = {"feet": 2, "left": 0, "right": 1, "tongue": 3}


def cache(s):
    f = WEIGHTS / "windows" / f"{s}.npz"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        t0, dec = time.time(), ArmDecoder(s, threads=4)
        sc, run, y = {m: [] for m in MODELS}, [], []
        for r, (X, ts, ys) in enumerate(load_runs(s, "E")):
            for t, lab in zip(ts, ys):
                ends = (t + 2 * FS + ENDS * FS).astype(int)
                if ends[0] < WIN or ends[-1] > X.shape[1]:
                    continue
                for m, v in dec.scores(np.stack([X[:, e - WIN:e] for e in ends])).items():
                    sc[m].append(v)
                run.append(r); y.append(lab)
        np.savez_compressed(f, run=run, label=y, **{m: np.array(v, np.float32) for m, v in sc.items()})
        print(s, len(y), f"{time.time() - t0:.0f} s", flush=True)
    return dict(np.load(f))


def decisions(p_mi, lab, p_rest, theta, seed=0, n=400, max_prompts=8):
    """Simulated decisions with real trials. Every decision draws new trials of the class the user wants."""
    rng = np.random.default_rng(seed)
    pool = {c: np.where(lab == k)[0] for c, k in CMD.items()}
    out = []
    for i in range(n):
        want = ("feet", "left", "right", "feet", "tongue")[i % 5]
        state = "parked" if i % 5 == 0 else "junction"
        paths = {b: rng.uniform(0.3, 0.97) for b in "LSR"}
        if rng.random() < 0.5:                                # a T-junction: one path is missing
            for b in rng.permutation([b for b in "LSR" if b != {"left": "L", "right": "R", "feet": "S"}.get(want)])[:1]:
                paths[b] = 0.0
        g, res = CommandGate(theta), None
        for k, t in enumerate(rng.permutation(pool[want])[:max_prompts]):
            g.add(p_mi[t])
            d = g.decide(state, paths)
            if d["issued"]:
                res = d["heard"]
                break
        # the same situation, but the user imagines nothing for one prompt
        g0 = CommandGate(theta); g0.add(p_rest[rng.integers(len(p_rest))])
        out.append((state, want, res, k + 1, g0.decide(state, paths)["issued"]))
    ok = np.array([o[1] == o[2] for o in out]); none = np.array([o[2] is None for o in out])
    return dict(correct=ok.mean(), wrong=(~ok & ~none).mean(), undecided=none.mean(), prompts=np.mean([o[3] for o in out]),
                false_at_rest=np.mean([o[4] for o in out]))


def main():
    sets = {**{m: (m,) for m in MODELS}, "all": MODELS}
    res = {k: {} for k in sets}
    timing = {m: [] for m in MODELS}
    for u in USERS:
        z = cache(u)
        cal, te, lab = z["run"] == 0, z["run"] > 0, z["label"]
        for m in MODELS:
            timing[m].append((z[m][te].argmax(-1) == lab[te][:, None]).mean(0))
        for name, ms in sets.items():
            c = Calibration().fit({m: z[m][cal, K_MI] for m in ms}, lab[cal], {m: z[m][cal, K_REST] for m in ms})
            p, _ = c.proba({m: z[m][te, K_MI] for m in ms})
            q, _ = c.proba({m: z[m][te, K_REST] for m in ms})
            four = p[:, [0, 1, 3, 4]]
            res[name][u] = dict(acc4=float((four.argmax(1) == lab[te]).mean()),
                                rest_auc=float(roc_auc_score(np.r_[np.zeros(len(p)), np.ones(len(q))], np.r_[p[:, 2], q[:, 2]])),
                                by_theta={str(t): {k: round(float(v), 4) for k, v in decisions(p, lab[te], q, t).items()}
                                          for t in THETAS})
    keys = ("correct", "wrong", "undecided", "prompts", "false_at_rest")
    for name, r in res.items():
        print(f"{name:15s} 4-class {np.mean([r[u]['acc4'] for u in USERS]):.3f}  rest AUC {np.mean([r[u]['rest_auc'] for u in USERS]):.3f}")
        for t in THETAS:
            print(f"    theta {t}: " + "  ".join(f"{k} {np.mean([r[u]['by_theta'][str(t)][k] for u in USERS]):.3f}" for k in keys))
    out = dict(window_end_s=ENDS.tolist(), accuracy_by_window_end={m: np.round(np.mean(v, 0), 4).tolist() for m, v in timing.items()},
               users=res)
    (WEIGHTS / "evaluation.json").write_text(json.dumps(out, indent=1))
    for m, v in out["accuracy_by_window_end"].items():
        print(f"{m:15s} window end 3.0 / 3.5 / 3.75 / 4.0 s: {v[14]:.2f} {v[16]:.2f} {v[17]:.2f} {v[18]:.2f}")
    print("per user, all, theta 0.8:", {u: res["all"][u]["by_theta"]["0.8"] for u in USERS})


if __name__ == "__main__":
    main()
