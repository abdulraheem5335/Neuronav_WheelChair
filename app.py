"""NeuroNav MVP dashboard (for the evaluator).

    .venv\\Scripts\\python -m streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from neuronav import BRANCHES  # noqa: E402
from neuronav.config import CFG, DATA, OUT  # noqa: E402
from neuronav.sim import Junction, VirtualUser, run_junction  # noqa: E402

st.set_page_config(page_title="NeuroNav MVP", layout="wide")
NAMES = {"L": "Left", "S": "Straight", "R": "Right"}
METHOD_NAMES = {"direct": "Direct MI (no vision)", "vanacker": "Vanacker 2007 (1 window x vision)",
                "stop_decide": "Stop & decide (Perrin / Heskebeck)", "ours": "Ours (anticipatory + pacing)",
                "ours_raw": "Ours, no calibration", "ours_day2": "Ours, day-2 recalibration",
                "ours_novision": "Ours, no vision prior", "ours_nopace": "Ours, no speed pacing"}


@st.cache_data
def users(prefix="A"):
    return sorted(p.name for p in (OUT / "decoders").glob(prefix + "*") if (p / "streams.npz").exists())


@st.cache_data
def meta(u):
    return json.loads((OUT / "decoders" / u / "meta.json").read_text())


@st.cache_resource
def streams(u):
    return dict(np.load(OUT / "decoders" / u / "streams.npz", allow_pickle=True))


def chosen(u):
    for tag in ("bnci", "mmidb"):
        f = OUT / "benchmark" / f"chosen_{tag}.json"
        if f.exists():
            c = json.loads(f.read_text())
            if u in c:
                return c[u]
    return [CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p]


def img(path, caption=None):
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"not generated yet: {Path(path).name}")


st.title("NeuroNav: the camera finds the paths, the brain picks one, speed follows confidence")
tabs = st.tabs(["1 Idea", "2 Demo video", "3 EEG decoder", "4 Vision", "5 Try a junction", "6 Benchmark",
                "7 Real vs simulated"])

# --------------------------------------------------------------------------- 1 idea
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
**Problem.** A wheelchair user who cannot use a joystick drives with motor imagery (imagine moving
the left or right hand). Decoding left vs right alone is a solved, saturated topic, and real
users only get it right ~65-80% of the time. One wrong decision at a corridor junction sends the
chair the wrong way.

**What we do instead.**
1. **The camera proposes options.** A vision model (SegFormer) looks at the corridor and reports
   which ways exist at the next junction (Left / Straight / Right), each with a confidence.
2. **The brain only has to pick among them.** The EEG decoder is *calibrated* (its 0.8 really
   means 80%), so its output can be treated as a probability.
3. **Bayesian fusion while moving.** A small change-point model asks "has the user started a
   command yet, and which one?" and keeps updating as the chair rolls toward the junction:
   *rest* = keep straight, *left hand* = take left, *right hand* = take right.
4. **Speed follows confidence.** The less sure the system is, the slower it drives. It only stops
   if it is still unsure at the junction itself. There is no fixed "stop and ask" phase.

**What is new compared with the closest work (2023-2026).** Shared control papers either fuse a
*single* EEG decision with the environment (Vanacker 2007, CVT-BCI 2023), or stop the chair and
then accumulate evidence (Perrin 2010, Heskebeck 2024). We do **anticipatory** decisions
(before the junction, while moving), with **calibrated** EEG probabilities, and couple the chair's
**speed to the posterior**. We also measure navigation directly, with real EEG of real users,
including the ~1/3 who are "poor performers".
""")
    with c2:
        st.markdown("**Pipeline**")
        st.code("""camera frame ──► SegFormer ──► branches {L,S,R} + confidence ─┐
                                                              ├─► change-point fusion ─► decision
EEG 2 s window ─► EA ─► EEGNet ─► temperature ─► p(L,R,rest) ┘          │
                                                                        ▼
                                                     speed = f(confidence, distance, obstacle)""",
                language=None)
        img(OUT / "figures" / "fig5_example_trace.png", "Same user, same EEG: stop-and-decide halts; ours slows and keeps rolling")

# --------------------------------------------------------------------------- 2 demo video
with tabs[1]:
    vids = sorted((OUT / "demo").glob("neuronav_demo_*.mp4"))
    if vids:
        v = st.selectbox("video", vids, format_func=lambda p: p.name)
        u = v.stem.split("_")[-1]
        if (OUT / "decoders" / u / "meta.json").exists():
            st.caption(f"EEG of user {u}: left-vs-right decoder accuracy on day 2 = "
                       f"{meta(u)['test_calibrated']['acc_lr']:.0%} (seed 0 = first set of trials, not a chosen one)")
        st.video(str(v))
        j = v.with_suffix(".json")
        if j.exists():
            res = json.loads(j.read_text())
            st.dataframe(pd.DataFrame([{k: r[k] for k in ("scene", "target", "choice", "correct", "decided_before_m",
                                                          "time_s", "wait_s", "eeg")} for r in res]),
                         hide_index=True)
    stats = OUT / "demo" / "demo_stats.csv"
    if stats.exists():
        d = pd.read_csv(stats)
        st.markdown(f"**Not cherry-picked:** the same 3 scenes were run for all 9 users x {d.seed.nunique()} "
                    f"different real trials each. Correct in **{d.correct.mean():.0%}** of {len(d)} scenes.")
        st.dataframe(d.pivot_table(index="user", columns="target", values="correct", aggfunc="mean").round(2))

# --------------------------------------------------------------------------- 3 decoder
with tabs[2]:
    st.markdown("""**Data:** BCI Competition IV-2a, 9 people, 22 EEG channels. Day 1 is used for training. Day 2,
recorded on another day, is used for testing only. Classes: left hand, right hand, rest. Model: EEGNet,
Euclidean alignment (from unlabelled day-2 data), then temperature scaling and conformal prediction.""")
    rows = []
    for u in users("A"):
        m = meta(u)
        rows.append(dict(user=u, left_vs_right=m["test_calibrated"]["acc_lr"], three_class=m["test_calibrated"]["acc"],
                         ECE_raw=m["test_uncalibrated"]["ece"], ECE_day1_cal=m["test_calibrated_day1"]["ece"],
                         ECE_day2_cal=m["test_calibrated"]["ece"],
                         conformal_coverage=m["test_calibrated_day1"].get("coverage")))
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format(precision=3), hide_index=True)
        st.caption(f"Mean left-vs-right accuracy {df.left_vs_right.mean():.2f}. "
                   f"{(df.left_vs_right < 0.7).sum()} of {len(df)} users are below 70%: the 'poor performers' "
                   f"the navigation layer has to cope with.")
    img(OUT / "figures" / "fig1_decoders.png")
    mm = users("S")
    if mm:
        acc = [meta(u)["test_calibrated"]["acc_lr"] for u in mm]
        st.markdown(f"**PhysioNet EEGMMIDB, {len(mm)} people, zero calibration** (decoder trained on other people): "
                    f"mean left-vs-right accuracy {np.mean(acc):.2f}, "
                    f"{np.mean(np.array(acc) < 0.7):.0%} of people below 70%.")
        img(OUT / "figures" / "fig6_mmidb_decoders.png")

# --------------------------------------------------------------------------- 4 vision
with tabs[3]:
    from neuronav.demo import _overlay
    clips = sorted(p.stem for p in (OUT / "vision").glob("*.npz"))
    clip = st.selectbox("corridor clip", clips)
    vis = np.load(OUT / "vision" / f"{clip}.npz", allow_pickle=True)
    k = st.slider("frame", 0, len(vis["frame_idx"]) - 1, len(vis["frame_idx"]) // 2)
    cap = cv2.VideoCapture(str(DATA / "video" / (clip.replace("_mirror", "") + ".mp4")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(vis["frame_idx"][k]))
    ok, fr = cap.read()
    c1, c2 = st.columns([3, 2])
    if ok:
        fr = cv2.resize(fr, (960, 540))
        if bool(vis["mirror"]):
            fr = cv2.flip(fr, 1)
        ov = _overlay(fr, vis["seg"][k], list(vis["openings"][k]), float(vis["obstacle"][k]))
        c1.image(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), caption="green = floor, boxes = side openings, red = obstacle on the path",
                 width="stretch")
    c2.metric("obstacle on path", f"{float(vis['obstacle'][k]):.2f}")
    c2.dataframe(pd.DataFrame({"branch": [NAMES[b] for b in BRANCHES], "confidence": vis["probs"][k].round(2)}),
                 hide_index=True)
    c2.line_chart(pd.DataFrame(vis["probs"], columns=[NAMES[b] for b in BRANCHES]))
    c2.caption("Branch confidence over the clip (smoothed). Model: SegFormer-B0 trained on ADE20K, used as is "
               "(no fine-tuning). Branch rules: floor reaching far ahead = straight; a doorway touching the floor = "
               "side opening.")

# --------------------------------------------------------------------------- 5 try a junction
with tabs[4]:
    st.markdown("Pick a real person's EEG and a junction. Every method then drives the same approach with "
                "**the same recorded brain signals** (replayed decoder outputs from day 2).")
    c1, c2, c3 = st.columns(3)
    allu = users("A") + users("S")
    u = c1.selectbox("EEG of user", allu, index=allu.index("A03") if "A03" in allu else 0)
    present = c2.multiselect("branches at the junction", list(BRANCHES), default=list(BRANCHES))
    target = c3.selectbox("user wants", present or ["S"], format_func=lambda b: NAMES[b])
    vc = {b: st.slider(f"vision confidence {NAMES[b]}", 0.15, 1.0, 0.8, 0.05, key=f"v{b}") for b in present}
    seed = st.number_input("seed (which real trials are replayed)", 0, 999, 0)
    if st.button("Drive", type="primary") and present:
        cfg = chosen(u)
        CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = cfg
        s, prior = streams(u), np.array(meta(u)["class_prior"])
        j = Junction(15.0, tuple(present), vc, target)
        res, traces = [], []
        for mth in ["direct", "vanacker", "stop_decide", "ours"]:
            r = run_junction(mth, j, VirtualUser(s, "calT", np.random.default_rng(seed)), prior,
                             np.random.default_rng(seed))
            res.append(dict(method=METHOD_NAMES[mth], chose=NAMES.get(r["choice"], r["choice"]),
                            correct=r["correct"], time_s=round(r["time"], 2), full_stops=r["stops"],
                            waited_s=r["wait"], collided=r["collided"]))
            tr = pd.DataFrame(r["trace"], columns=["t", "distance", "speed", "confidence", "imagining"])
            tr["method"] = METHOD_NAMES[mth]
            traces.append(tr)
        st.dataframe(pd.DataFrame(res), hide_index=True)
        tr = pd.concat(traces)
        a, b = st.columns(2)
        a.markdown("speed (m/s) vs time (s)")
        a.line_chart(tr, x="t", y="speed", color="method")
        b.markdown("distance to junction (m) vs time (s)")
        b.line_chart(tr, x="t", y="distance", color="method")
        st.caption(f"Fusion settings for {u} (chosen on the other users): lambda={cfg[0]}, hazard={cfg[1]}, "
                   f"commit threshold={cfg[2]}.")

# --------------------------------------------------------------------------- 6 benchmark
with tabs[5]:
    for tag, title in [("bnci", "BCI IV-2a (9 users, personal decoders, cross-day)"),
                       ("mmidb", "PhysioNet EEGMMIDB (cross-subject, zero calibration)")]:
        f = OUT / "benchmark" / f"summary_{tag}.csv"
        if not f.exists():
            continue
        st.subheader(title)
        sm = pd.read_csv(f).set_index("method")
        sm.index = [METHOD_NAMES.get(i, i) for i in sm.index]
        st.dataframe(sm.style.format(precision=2))
        img(OUT / "figures" / f"fig2_benchmark_{tag}.png")
        if tag == "bnci":
            c1, c2 = st.columns(2)
            with c1:
                img(OUT / "figures" / "fig3_tradeoff_bnci.png")
            with c2:
                img(OUT / "figures" / "fig4_decoder_vs_navigation.png",
                    "Making a good decoder worse on purpose: our fusion keeps working longer")
            per = pd.read_csv(OUT / "benchmark" / "per_user_bnci.csv")
            st.dataframe(per.pivot(index="user", columns="method", values="junction_acc")
                         .rename(columns=METHOD_NAMES).round(2))
        else:
            img(OUT / "figures" / "fig7_mmidb_decoder_vs_navigation.png",
                "One dot per person: how navigation success depends on the person's decoder accuracy")
    st.caption("Routes: 6 junctions each, 10-25 m apart, mix of T and cross junctions, vision confidence 0.3-0.97, "
               "10% chance of a false branch. Fusion settings are chosen leave-one-user-out (never on the test user).")

# --------------------------------------------------------------------------- 7 honesty
with tabs[6]:
    st.markdown("""
| Part | Status in this MVP |
|---|---|
| EEG signals | **Real**: public recordings (BCI IV-2a, PhysioNet). Test data is from a different day (2a) or different people (PhysioNet) than training. |
| EEG decoder | **Real**: EEGNet trained here, runs on every 2 s window, calibrated. |
| Corridor video | **Real** stock footage of hospital corridors (Pexels, free licence). The "right turn" scene is a mirrored copy of the "left turn" clip. |
| Vision model | **Real**: SegFormer-B0 (ADE20K) runs on every frame. Branch and obstacle rules are our own simple heuristics. |
| Fusion and speed control | **Real** code, the part we contribute. |
| Chair motion and distance | **Simulated.** A stock video has no depth and cannot be driven. Distance comes from the scenario, and motion is shown by playing and zooming the clip at the chair's speed. |
| User timing | **Simulated**: the replayed EEG trial starts when the user "decides" (0.75 s after the junction becomes visible). |
| Benchmark routes | **Simulated** 2D routes. Vision confidence is drawn at random, not taken from video. |
| Live headset | **Not yet.** The code takes 2 s windows of any 22- or 21-channel EEG, so a headset can replace the replay later. |
""")
