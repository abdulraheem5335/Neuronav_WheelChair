"""Collect the MVP's results into small files for the website (web/public/data, web/public/media).

  npm run data        (from mvp/web; uses ../../.venv or $NEURONAV_PYTHON)
Every number on the website comes from these files. Nothing is typed in by hand.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

WEB = Path(__file__).resolve().parents[1]
MVP = WEB.parent
OUT, DATA, MEDIA = MVP / "outputs", WEB / "public" / "data", WEB / "public" / "media"
sys.path[:0] = [str(MVP), str(MVP / "gazebo" / "src" / "neuronav_wheelchair")]


def put(name, obj):
    (DATA / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))
    print(name, f"{(DATA / f'{name}.json').stat().st_size / 1024:.0f} kB")


def models():
    e = json.loads((OUT / "arm_models" / "evaluation.json").read_text())
    thetas = list(next(iter(e["users"]["all"].values()))["by_theta"])
    out = {}
    for m, users in e["users"].items():
        u = list(users.values())
        out[m] = dict(accuracy=float(np.mean([x["acc4"] for x in u])), rest_auc=float(np.mean([x["rest_auc"] for x in u])),
                      per_user=[round(x["acc4"], 4) for x in u],
                      theta={t: {k: round(float(np.mean([x["by_theta"][t][k] for x in u])), 4) for k in u[0]["by_theta"][t]}
                             for t in thetas})
    put("models", dict(models=out, thetas=thetas, window_end=e["window_end_s"], timing=e["accuracy_by_window_end"]))


def benchmark():
    d = {}
    for tag in ("bnci", "mmidb"):
        s = pd.read_csv(OUT / "benchmark" / f"summary_{tag}.csv").round(4)
        p = pd.read_csv(OUT / "benchmark" / f"per_user_{tag}.csv")
        p = p[p.method.isin(["ours", "stop_decide", "vanacker"])]
        d[tag] = dict(summary=s.to_dict("records"), users=int(p.user.nunique()),
                      per_user=[dict(user=u, decoder=round(float(g.dec_acc_lr.iloc[0]), 4),
                                     **{m: round(float(g[g.method == m].junction_acc.iloc[0]), 4)
                                        for m in ("ours", "stop_decide", "vanacker")}) for u, g in p.groupby("user")])
    put("benchmark", d)


def comparison():
    s = pd.read_csv(OUT / "decoder_comparison" / "driving_summary.csv")
    put("comparison", s[s.method == "ours"].drop(columns="method").round(4).to_dict("records"))


def vision():
    from neuronav.demo import _overlay
    clips = []
    for f, name in (("pexels_5203511", "Ward corridor, side doors"), ("pexels_36718656", "Corridor with a trolley"),
                    ("pexels_5203510", "Turning off the main corridor")):
        z = np.load(OUT / "vision" / f"{f}.npz", allow_pickle=True)
        cap = cv2.VideoCapture(str(MVP / "data" / "video" / f"{f}.mp4"))
        w = cv2.VideoWriter(str(MEDIA / f"{f}.webm"), cv2.VideoWriter_fourcc(*"VP80"), 10, (960, 540))
        for k, i in enumerate(z["frame_idx"]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            fr = cv2.resize(fr, (960, 540))
            fr = _overlay(fr, z["seg"][k], list(z["openings"][k]), float(z["obstacle"][k]))
            w.write(fr)
            if k == len(z["frame_idx"]) * 2 // 3:
                cv2.imwrite(str(MEDIA / f"{f}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 86])
        w.release()
        clips.append(dict(id=f, name=name, fps=10, probs=np.round(z["probs"], 3).tolist(),
                          obstacle=np.round(z["obstacle"], 3).astype(float).tolist()))
    put("vision", clips)


def replay():
    """The newest finished run with all arm models and SegFormer: what the home page plays."""
    from neuronav.sim import make_route
    from neuronav_wheelchair.layout import build, to_json
    runs = [json.loads(p.read_text()) for p in sorted((OUT / "gazebo").glob("*arm_models_segformer*.json"))]
    r = [x for x in runs if x["model"] == "all" and x["success"]][-1]
    route = r.get("route") or to_json(build(make_route(np.random.default_rng(1000 + r["route_seed"])), r["route_seed"]))
    keep = ("subject", "time", "junction_acc", "min_clearance_m", "stops", "vision_frames")
    put("replay", dict(**{k: r[k] for k in keep}, route={k: route[k] for k in ("cell", "start", "finish", "junctions", "start_heading")},
                       trace=[[t[0], t[2], t[3], t[4], t[7]] for t in r["trace"]],
                       commands=[c for c in r["commands"] if c["kind"] == "command"]))


def trial(subject="A03"):
    """One real prompt: the first left-hand trial of the first test run, and what the models really answer."""
    from arm_models.commands import CommandGate
    from arm_models.decoders import ArmDecoder, load_runs, trial_window
    X, ts, ys = load_runs(subject, "E")[1]
    i = int(np.where((ys == 0) & (ts > 1200))[0][0])
    w = trial_window(X, ts[i])
    p, v = ArmDecoder(subject).calibrate().proba(w[None])
    g = CommandGate()
    g.add(p[0])
    pr = np.load(OUT / "vision" / "pexels_5203511.npz", allow_pickle=True)["probs"]
    paths = dict(zip("LSR", map(float, pr[len(pr) * 2 // 3].round(3))))        # of the corridor picture shown beside it
    decision = dict(g.decide("junction", paths), paths=paths)
    s = sosfiltfilt(butter(4, (4, 30), btype="band", fs=250, output="sos"), w, axis=1)[[7, 9, 11]]
    s = s / np.percentile(np.abs(s), 99)
    put("trial", dict(subject=subject, source=f"day 2, run 2, trial {i + 1}", channels=["C3", "Cz", "C4"],
                      eeg=np.round(s[:, ::2], 2).tolist(), p5=np.round(p[0], 3).tolist(), decision=decision,
                      votes={m: np.round(a[0], 3).tolist() for m, a in v.items()}))


def media():
    shutil.copy(OUT / "demo" / "neuronav_demo_A03.mp4", MEDIA / "demo.mp4")
    c = cv2.VideoCapture(str(MEDIA / "demo.mp4"))
    c.set(cv2.CAP_PROP_POS_MSEC, 9000)
    cv2.imwrite(str(MEDIA / "demo.jpg"), c.read()[1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    d = pd.read_csv(OUT / "demo" / "demo_stats.csv")
    put("demo", dict(scenes=len(d), correct=round(float(d.correct.mean()), 4), users=int(d.user.nunique()), seeds=int(d.seed.nunique())))


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    for f in (models, benchmark, comparison, vision, replay, trial, media):
        f()
