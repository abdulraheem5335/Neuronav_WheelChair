"""Figures + the "does a better decoder make a better wheelchair?" sweep.

    python scripts/analysis.py            # writes outputs/figures/*.png and outputs/benchmark/sweep_bnci.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronav.config import CFG, OUT  # noqa: E402
from neuronav.decoder import reliability, ece  # noqa: E402
from neuronav.sim import make_route, run_route, run_junction, VirtualUser  # noqa: E402

FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BM = OUT / "benchmark"
LABEL = {"direct": "Direct MI (no vision)", "vanacker": "Vanacker 2007", "stop_decide": "Stop & decide",
         "ours": "Ours", "ours_raw": "Ours: no calibration", "ours_day2": "Ours: day-2 recal.",
         "ours_novision": "Ours: no vision prior", "ours_nopace": "Ours: no speed pacing"}
COLORS = {"direct": "#bc4749", "vanacker": "#8d99ae", "stop_decide": "#6d597a", "ours": "#2a9d8f"}
C_OURS, C_BASE, C_ABL = "#2a9d8f", "#8d99ae", "#e9c46a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def color(m):
    return COLORS.get(m, C_ABL)


def load_streams(u):
    d = OUT / "decoders" / u
    return dict(np.load(d / "streams.npz", allow_pickle=True)), json.loads((d / "meta.json").read_text())


def fig_decoders(users):
    metas = [load_streams(u)[1] for u in users]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(users))
    ax[0].bar(x - 0.2, [m["test_calibrated"]["acc_lr"] for m in metas], 0.4, label="left vs right", color=C_OURS)
    ax[0].bar(x + 0.2, [m["test_calibrated"]["acc"] for m in metas], 0.4, label="3-class (+rest)", color=C_BASE)
    ax[0].axhline(0.5, ls=":", c="k", lw=0.8); ax[0].axhline(1 / 3, ls=":", c="grey", lw=0.8)
    ax[0].set_xticks(x, users); ax[0].set_ylim(0, 1); ax[0].set_title("Decoder accuracy on day 2 (unseen)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].bar(x - 0.27, [m["test_uncalibrated"]["ece"] for m in metas], 0.27, label="raw", color="#e76f51")
    ax[1].bar(x, [m["test_calibrated_day1"]["ece"] for m in metas], 0.27, label="day-1 temperature", color=C_OURS)
    ax[1].bar(x + 0.27, [m["test_calibrated"]["ece"] for m in metas], 0.27, label="day-2 recalibrated", color=C_ABL)
    ax[1].set_xticks(x, users); ax[1].set_title("Calibration error (ECE, lower = better)")
    ax[1].legend(frameon=False, fontsize=8)
    # pooled reliability diagram from the exported streams (late MI windows + rest windows)
    P_raw, P_cal, Y = [], [], []
    for u in users:
        s, _ = load_streams(u)
        k = np.where(s["stream_t"] >= 2.5)[0]
        P_raw.append(s["mi_raw"][:, k].reshape(-1, 3)); P_cal.append(s["mi_calT"][:, k].reshape(-1, 3))
        Y.append(np.repeat(s["mi_lab"], len(k)))
        rr = np.concatenate([r for r in s["rest_raw"] if len(r)]); rc = np.concatenate([r for r in s["rest_calT"] if len(r)])
        P_raw.append(rr); P_cal.append(rc); Y.append(np.full(len(rr), 2))
    P_raw, P_cal, Y = np.concatenate(P_raw), np.concatenate(P_cal), np.concatenate(Y)
    for P, lab, c in [(P_raw, f"raw (ECE {ece(P_raw, Y):.3f})", "#e76f51"),
                      (P_cal, f"calibrated (ECE {ece(P_cal, Y):.3f})", C_OURS)]:
        rows = reliability(P, Y)
        ax[2].plot([r[0] for r in rows], [r[1] for r in rows], "o-", c=c, label=lab)
    ax[2].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[2].set_xlabel("decoder confidence"); ax[2].set_ylabel("actual accuracy")
    ax[2].set_title("Reliability (all users pooled)"); ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig1_decoders.png", dpi=150); plt.close(fig)


def fig_benchmark(tag="bnci"):
    per = pd.read_csv(BM / f"per_user_{tag}.csv")
    methods = ["direct", "vanacker", "stop_decide", "ours", "ours_raw", "ours_novision", "ours_nopace"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (col, title) in enumerate([("junction_acc", "Correct junction decisions"),
                                      ("time_s", "Time per route (s, lower = better)"),
                                      ("stops", "Full stops per route")]):
        means = [per[per.method == m][col].mean() for m in methods]
        ax[i].bar(range(len(methods)), means, color=[color(m) for m in methods])
        for j, m in enumerate(methods):
            vals = per[per.method == m][col].values
            ax[i].scatter(np.full(len(vals), j) + np.random.default_rng(j).uniform(-0.18, 0.18, len(vals)),
                          vals, s=10, c="k", alpha=0.5, zorder=3)
            ax[i].text(j, means[j], f"{means[j]:.2f}" if col == "junction_acc" else f"{means[j]:.0f}" if col == "time_s" else f"{means[j]:.1f}",
                       ha="center", va="bottom", fontsize=8)
        ax[i].set_xticks(range(len(methods)), [LABEL[m] for m in methods], fontsize=8, rotation=35, ha="right")
        ax[i].set_title(title)
    ax[0].set_ylim(0, 1.05)
    n_routes = pd.read_csv(BM / f"results_{tag}.csv", usecols=["route"]).route.nunique()
    fig.suptitle(f"Virtual-user benchmark: {per.user.nunique()} real EEG users x {n_routes} routes x 6 junctions (dots = users)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / f"fig2_benchmark_{tag}.png", dpi=150); plt.close(fig)

    summ = per.groupby("method")[["junction_acc", "time_s"]].mean()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for m in ["direct", "vanacker", "stop_decide", "ours", "ours_nopace"]:
        ax.scatter(summ.loc[m, "time_s"], summ.loc[m, "junction_acc"], s=120, c=color(m), edgecolor="k", zorder=3)
        ax.annotate(LABEL[m].replace("\n", " "), (summ.loc[m, "time_s"], summ.loc[m, "junction_acc"]),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax.set_xlabel("time per route (s)  <- faster"); ax.set_ylabel("correct junction decisions  -> better")
    ax.set_title("Speed vs. accuracy trade-off")
    fig.tight_layout(); fig.savefig(FIG / f"fig3_tradeoff_{tag}.png", dpi=150); plt.close(fig)


def sweep(users=("A08", "A07", "A03"), eps_list=(0, 0.2, 0.4, 0.55, 0.7, 0.85), routes=25):
    """Degrade a good decoder on purpose and watch navigation accuracy (C5)."""
    chosen = json.loads((BM / "chosen_bnci.json").read_text())
    rows = []
    for u in users:
        s0, meta = load_streams(u)
        prior = np.array(meta["class_prior"])
        CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = chosen[u]
        for eps in eps_list:
            rng = np.random.default_rng(7)
            s = dict(s0)
            noise = lambda a: (1 - eps) * a + eps * rng.dirichlet([1, 1, 1], size=a.shape[:-1])  # noqa: E731
            s["mi_calT"] = noise(s0["mi_calT"])
            s["rest_calT"] = np.array([noise(r) if len(r) else r for r in s0["rest_calT"]], dtype=object)
            k = np.where(s["stream_t"] >= 2.5)[0]
            acc_lr = float((s["mi_calT"][:, k, :2].argmax(-1) == s["mi_lab"][:, None]).mean())
            for mth in ["vanacker", "stop_decide", "ours"]:
                acc = [run_route(mth, make_route(np.random.default_rng(1000 + r)), s, prior, seed=r)["junction_acc"]
                       for r in range(routes)]
                rows.append(dict(user=u, eps=eps, dec_acc_lr=acc_lr, method=mth, nav_acc=float(np.mean(acc))))
    df = pd.DataFrame(rows)
    df.to_csv(BM / "sweep_bnci.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for mth in ["vanacker", "stop_decide", "ours"]:
        g = df[df.method == mth].groupby("eps")[["dec_acc_lr", "nav_acc"]].mean()
        ax.plot(g.dec_acc_lr, g.nav_acc, "o-", c=color(mth), label=LABEL[mth].replace("\n", " "))
    per = pd.read_csv(BM / "per_user_bnci.csv")
    p = per[per.method == "ours"].set_index("user")
    xs = []
    for u in p.index:                       # same window-level measure as the sweep
        su, _ = load_streams(u)
        k = np.where(su["stream_t"] >= 2.5)[0]
        xs.append(float((su["mi_calT"][:, k, :2].argmax(-1) == su["mi_lab"][:, None]).mean()))
    ax.scatter(xs, p.junction_acc, marker="x", c="k", label="9 real users (ours)")
    for x_, (u, row) in zip(xs, p.iterrows()):
        ax.annotate(u, (x_, row.junction_acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("decoder left/right accuracy (window level)")
    ax.set_ylabel("correct junction decisions")
    ax.set_title("Does a better decoder make a better wheelchair?")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig4_decoder_vs_navigation.png", dpi=150); plt.close(fig)
    return df


def fig_trace(user="A08", seed=3):
    s, meta = load_streams(user)
    prior = np.array(meta["class_prior"])
    chosen = json.loads((BM / "chosen_bnci.json").read_text())
    CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = chosen[user]
    from neuronav.sim import Junction
    j = Junction(15.0, ("L", "S", "R"), {"L": 0.6, "S": 0.9, "R": 0.6}, "L")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for mth in ["stop_decide", "ours"]:
        u = VirtualUser(s, "calT", np.random.default_rng(seed))
        r = run_junction(mth, j, u, prior, None)
        tr = np.array(r["trace"])
        ax[0].plot(tr[:, 0], tr[:, 2], c=color(mth), label=LABEL[mth].replace("\n", " "))
        ax[1].plot(tr[:, 0], tr[:, 1], c=color(mth), label=f"{LABEL[mth]}: {r['choice']} in {r['time']:.1f} s")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("speed (m/s)"); ax[0].set_title("Speed while approaching a junction")
    ax[1].axhline(0, c="k", lw=0.8); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("distance to junction (m)")
    ax[1].set_title(f"User {user} wants LEFT (real EEG)")
    ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig5_example_trace.png", dpi=150); plt.close(fig)


def fig_mmidb():
    """Cross-subject (zero-calibration) results on ~105 PhysioNet people."""
    users = sorted(p.name for p in (OUT / "decoders").glob("S*") if (p / "meta.json").exists())
    metas = [load_streams(u)[1] for u in users]
    lr = np.array([m["test_calibrated"]["acc_lr"] for m in metas])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(lr, bins=np.arange(0.3, 1.01, 0.05), color=C_OURS, edgecolor="white")
    ax[0].axvline(0.5, ls=":", c="k", lw=0.8); ax[0].axvline(0.7, ls="--", c="grey", lw=0.8)
    ax[0].set_xlabel("left-vs-right accuracy (2-way, window level)"); ax[0].set_ylabel("people")
    ax[0].set_title(f"{len(users)} people, decoder trained on other people\n"
                    f"mean {lr.mean():.2f}, {np.mean(lr < 0.7):.0%} below 0.70")
    e = [[m[k]["ece"] for m in metas] for k in ("test_uncalibrated", "test_calibrated", "test_user_calibrated")]
    ax[1].bar(range(3), [np.mean(v) for v in e], color=["#e76f51", C_OURS, C_ABL])
    ax[1].set_xticks(range(3), ["raw", "zero-calibration\n(temperature from\nother people)", "per-user temperature\n(first run)"])
    ax[1].set_title("Calibration error (ECE, lower = better)")
    fig.tight_layout(); fig.savefig(FIG / "fig6_mmidb_decoders.png", dpi=150); plt.close(fig)

    per = BM / "per_user_mmidb.csv"
    if not per.exists():
        return
    per = pd.read_csv(per)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for m in ["vanacker", "stop_decide", "ours"]:
        q = per[per.method == m]
        ax.scatter(q.dec_acc_lr, q.junction_acc, s=12, alpha=0.55, c=color(m), label=LABEL[m])
        # binned means
        bins = np.arange(0.3, 1.01, 0.1)
        idx = np.digitize(q.dec_acc_lr, bins)
        xs = [q.dec_acc_lr[idx == i].mean() for i in np.unique(idx) if (idx == i).sum() >= 3]
        ys = [q.junction_acc[idx == i].mean() for i in np.unique(idx) if (idx == i).sum() >= 3]
        ax.plot(xs, ys, "-", c=color(m), lw=2)
    ax.set_xlabel("decoder left-vs-right accuracy (each dot = one person)")
    ax.set_ylabel("correct junction decisions")
    ax.set_title(f"{per.user.nunique()} people, zero calibration: decoder vs navigation")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig7_mmidb_decoder_vs_navigation.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    if "--mmidb" in sys.argv:
        fig_mmidb()
        fig_benchmark("mmidb")
        sys.exit()
    users = sorted(p.name for p in (OUT / "decoders").glob("A*"))
    fig_decoders(users)
    fig_benchmark("bnci")
    fig_trace()
    print(sweep().groupby(["method", "eps"])[["dec_acc_lr", "nav_acc"]].mean().round(3))
    print("figures in", FIG)
