"""Render the evaluator demo: a real corridor video + real EEG decoded live + the fusion.

What is real and what is simulated (also printed on screen):
  REAL      corridor video (Pexels), the vision model's output on every frame, the EEG
            (BCI IV-2a, day-2 recording of one person, never seen in training), the decoder
            running on each 2 s window as the demo plays, the fusion and speed logic.
  SIMULATED the chair's motion: a stock video has no depth sensor and cannot be driven,
            so distance to the junction comes from the scenario, forward motion is shown by
            playing/zooming the clip at the chair's speed, and the turn by panning.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from . import BRANCHES
from .config import CFG, DATA, OUT
from .decoder import CalibratedDecoder, EEGNet
from .eeg import load_bnci, BNCI_CHANNELS
from .fusion import BranchFusion, speed
from .vision import FLOOR, STRUCTURE, DOOR

W_OUT, H_OUT = 1280, 720
VID_W, VID_H = 860, 484
FPS = 20
SUB = int(FPS * CFG.motion.dt)          # video frames per 0.25 s step
FONT = cv2.FONT_HERSHEY_SIMPLEX
COL = {"L": (255, 170, 60), "S": (90, 220, 90), "R": (60, 140, 255),
       "left": (255, 170, 60), "right": (60, 140, 255), "rest": (90, 220, 90)}
NAMES = {"L": "LEFT", "S": "STRAIGHT", "R": "RIGHT"}


@dataclass
class Scene:
    clip: str            # cached vision tag, e.g. "pexels_5203511"
    target: str          # "L" / "S" / "R"
    title: str
    junction_m: float = 8.0


# --------------------------------------------------------------------------- helpers
def load_decoder(subject: str):
    d = OUT / "decoders" / subject
    meta = json.loads((d / "meta.json").read_text())
    net = EEGNet(meta["n_ch"], meta["n_t"], 3, drop=CFG.train.dropout, k=CFG.eeg.fs // 2)
    net.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
    dec = CalibratedDecoder(net=net, ea=np.load(d / "ea_E.npy"),
                            temperature=meta["temperature_day1"], q_hat=meta["q_hat_day1"],
                            class_prior=np.array(meta["class_prior"]))
    return dec, meta


class EEGStream:
    """Continuous real EEG for the scene: rest, then (if a turn is wanted) a real MI trial."""

    """Same windows, in the same order, as the benchmark's virtual user (sim.VirtualUser):
    rest pauses while riding along; once the user decides (0.75 s after the junction is
    seen) a real imagery trial, starting 0.5 s before its cue; if more time is needed, the
    imagery part of further trials of the same hand. Every 2 s window lies inside one real
    recording segment (never across a cut), exactly as the decoder saw it offline.
    """

    def __init__(self, subject: int, target: str, seed: int):
        from .eeg import rest_stream_windows, stream_windows
        sess = load_bnci(subject, "E")
        rng = np.random.default_rng(seed)
        test = list(range(1, len(sess.runs)))
        segs = [(ri, s, e) for ri in test for s, e in sess.runs[ri].rest]
        rest = []
        for i in rng.permutation(len(segs)):
            ri, s, e = segs[i]
            rest += list(rest_stream_windows(sess.runs[ri], (s, e)))
        self.target = target
        n_react = int(round(CFG.motion.reaction_s / CFG.eeg.step_s))
        if target == "S":
            self.windows = rest
            self.onset = None
            self.info = "rest pauses of the day-2 recording"
        else:
            cls = 0 if target == "L" else 1
            cands = [(ri, c) for ri in test for c, l in zip(sess.runs[ri].cues, sess.runs[ri].labels) if l == cls]
            order = rng.permutation(len(cands))
            ri, cue = cands[order[0]]
            w, _ = stream_windows(sess.runs[ri], cue)
            self.windows = rest[:n_react] + list(w)
            for k in order[1:6]:
                r2, c2 = cands[k]
                self.windows += list(stream_windows(sess.runs[r2], c2)[0][4:])
            self.onset = CFG.motion.reaction_s          # scene time when imagery starts
            self.info = f"run {ri + 1}, trial at {cue / CFG.eeg.fs:.1f} s ({'left' if cls == 0 else 'right'} hand)"
        self.i = 0

    def next_window(self):
        w = self.windows[self.i % len(self.windows)]
        self.i += 1
        return w


def _bar(img, x, y, w, h, frac, color, label, value_txt):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * np.clip(frac, 0, 1)), y + h), color, -1)
    cv2.putText(img, label, (x - 78, y + h - 3), FONT, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(img, value_txt, (x + w + 6, y + h - 3), FONT, 0.45, (230, 230, 230), 1, cv2.LINE_AA)


def _text(img, s, xy, scale=0.5, color=(235, 235, 235), th=1):
    cv2.putText(img, s, xy, FONT, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, FONT, scale, color, th, cv2.LINE_AA)


def _overlay(frame, seg, openings, obstacle):
    """Tint floor green, outline openings, tint obstacle pixels red (on the full frame)."""
    h, w = frame.shape[:2]
    sh, sw = seg.shape
    floor = np.isin(seg, FLOOR)
    obj = ~np.isin(seg, STRUCTURE)
    y0 = int(0.55 * sh)
    roi = np.zeros_like(obj)
    cols = np.where(floor[y0:].any(0))[0]
    if len(cols):
        lo, hi = np.percentile(cols, [10, 90]).astype(int)
        roi[y0:, lo:hi + 1] = True
    tint = np.zeros((sh, sw, 3), np.uint8)
    tint[floor] = (60, 200, 60)
    tint[obj & roi] = (40, 40, 230)
    tint = cv2.resize(tint, (w, h), interpolation=cv2.INTER_NEAREST)
    m = tint.any(2)
    out = frame.copy()
    out[m] = (0.62 * frame[m] + 0.38 * tint[m]).astype(np.uint8)
    for side, x0, y0_, x1, y1, conf in openings:
        p0, p1 = (int(x0 * w), int(y0_ * h)), (int(x1 * w), int(y1 * h))
        cv2.rectangle(out, p0, p1, COL[side], 3)
        _text(out, f"opening {NAMES[side]} {conf:.2f}", (p0[0], max(18, p0[1] - 8)), 0.6, COL[side], 2)
    return out


def _crop(frame, zoom, cx, cy):
    h, w = frame.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x0 = int(np.clip(cx - cw / 2, 0, w - cw))
    y0 = int(np.clip(cy - ch / 2, 0, h - ch))
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (VID_W, VID_H))


# --------------------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, subject: int, seed: int = 0, dry: bool = False):
        self.dry = dry                       # dry = same logic, no drawing (for batch statistics)
        self.subject = subject
        self.sid = f"A{subject:02d}"
        self.dec, self.meta = load_decoder(self.sid)
        self.seed = seed
        self.ch_idx = [BNCI_CHANNELS.index(c) for c in ("C3", "Cz", "C4")]

    def title_card(self, writer, lines, seconds=2.5):
        if self.dry:
            return
        img = np.full((H_OUT, W_OUT, 3), 22, np.uint8)
        for i, (s, sc, col) in enumerate(lines):
            size = cv2.getTextSize(s, FONT, sc, 2)[0]
            cv2.putText(img, s, ((W_OUT - size[0]) // 2, 250 + 60 * i), FONT, sc, col, 2, cv2.LINE_AA)
        for _ in range(int(seconds * FPS)):
            writer.write(img)

    def scene(self, writer, sc: Scene, idx: int):
        vis = np.load(OUT / "vision" / f"{sc.clip}.npz", allow_pickle=True)
        mirror = bool(vis["mirror"])
        cap = cv2.VideoCapture(str(DATA / "video" / (sc.clip.replace("_mirror", "") + ".mp4")))
        frames = []
        while not self.dry:
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (960, 540))
            frames.append(cv2.flip(f, 1) if mirror else f)
        n_src = int(vis["n_frames"]) if self.dry else len(frames)
        fidx = vis["frame_idx"]

        def vis_at(i):
            k = int(np.clip(np.searchsorted(fidx, i), 0, len(fidx) - 1))
            return k

        k0 = vis_at(0)
        vprob = vis["probs"][k0]
        vision = {b: float(p) for b, p in zip(BRANCHES, vprob)}
        fusion = BranchFusion(vision, self.dec.class_prior)
        stream = EEGStream(self.subject, sc.target, self.seed + idx)
        intro = [(f"Scene {idx}: {sc.title}", 1.0, (255, 255, 255)),
                 (f"Camera at the start sees: " + "  ".join(f"{NAMES[b]} {vision[b]:.2f}" for b in BRANCHES)
                  + "  (updated every step)",
                  0.8, (200, 200, 200)),
                 (f"User wants: {NAMES[sc.target]}   |   EEG: subject {self.sid}, {stream.info}",
                  0.7, COL[sc.target])]
        self.title_card(writer, intro)

        m = CFG.motion
        d, t, wait = sc.junction_m, 0.0, 0.0
        committed, choice, d_commit = None, None, None
        log = []
        eeg_hist = np.zeros((3, int(4 * CFG.eeg.fs)), np.float32)
        p_eeg = np.array([1 / 3] * 3)
        post = fusion.posterior()
        turning, turn_t = False, 0.0
        while True:
            w = stream.next_window()
            p_eeg = self.dec.proba(w[None])[0]                     # live decoding
            new = w[self.ch_idx, -int(CFG.eeg.step_s * CFG.eeg.fs):]
            eeg_hist = np.concatenate([eeg_hist[:, new.shape[1]:], new], axis=1)
            src_i = int(np.clip((1 - max(d, 0) / sc.junction_m) * (n_src - 1), 0, n_src - 1))
            k = vis_at(src_i)
            obstacle = float(vis["obstacle"][k])
            if committed is None and not turning:
                vision = {b: float(p) for b, p in zip(BRANCHES, vis["probs"][k])}
                fusion.set_vision(vision)                          # camera keeps looking
                post = fusion.update(p_eeg, dist=d)
                if fusion.committed:
                    committed, choice, d_commit = fusion.committed, fusion.committed, d
            v = speed(post, committed is not None, d, obstacle)
            if committed is None and d <= m.d_safe + 1e-6:
                v = 0.0
                wait += m.dt
                if wait > m.wait_timeout_s:
                    committed = choice = fusion.default(); d_commit = d
            imagining = stream.onset is not None and t >= stream.onset
            status = self._status(committed, choice, sc.target, d, v, obstacle, imagining, wait)
            log.append(dict(t=t, d=d, v=v, p_eeg=p_eeg.tolist(), post=post.tolist(),
                            branches=fusion.branches, committed=committed, obstacle=obstacle))
            for sub in range(0 if self.dry else SUB):
                frac = sub / SUB
                dd = d - v * m.dt * frac
                si = int(np.clip((1 - max(dd, 0) / sc.junction_m) * (n_src - 1), 0, n_src - 1))
                kk = vis_at(si)
                seg = vis["seg"][kk]
                ov = _overlay(frames[si], seg, list(vis["openings"][kk]), obstacle)
                prog = 1 - max(dd, 0) / sc.junction_m
                zoom = 1.0 + 0.55 * prog
                cx = 960 * (0.5 + (float(vis["vp_x"][kk]) - 0.5) * prog)
                cy = 540 * 0.5
                if turning:
                    shift = min(1.0, (turn_t + frac * m.dt) / 1.5)
                    cx += {"L": -1, "R": 1, "S": 0}[choice] * shift * 400
                    zoom += 0.25 * shift
                vid = _crop(ov, zoom, cx, cy)
                canvas = self._panel(vid, eeg_hist, p_eeg, post, fusion.branches, v, d, status,
                                     sc, vision, committed, obstacle, t + frac * m.dt)
                writer.write(canvas)
            t += m.dt
            d -= v * m.dt
            if turning:
                turn_t += m.dt
                if turn_t >= 1.75:
                    break
            elif committed is not None and d <= -0.3:
                turning = True
            if t > 40:
                break
        ok = choice == sc.target
        self.title_card(writer, [
            (f"Scene {idx} result: chair chose {NAMES.get(choice, '?')} - "
             f"{'CORRECT' if ok else 'WRONG'} (user wanted {NAMES[sc.target]})", 0.9,
             (120, 230, 120) if ok else (90, 90, 240)),
            (f"decided {d_commit:.1f} m before the junction, {t:.1f} s, "
             f"{'no stop' if wait == 0 else f'stopped {wait:.1f} s'}", 0.75, (220, 220, 220))], 2.0)
        return dict(scene=idx, clip=sc.clip, target=sc.target, choice=choice, correct=bool(ok),
                    decided_before_m=d_commit, time_s=t, wait_s=wait, eeg=stream.info, log=log)

    def _status(self, committed, choice, target, d, v, obstacle, imagining, wait):
        if committed:
            return f"COMMITTED: {NAMES[choice]}  -> executing path"
        s = "riding along, listening..." if not imagining else f"user is imagining {NAMES[target]} hand..." \
            if target != "S" else "user keeps resting (= continue)"
        if v == 0:
            s = f"not sure yet - waiting at junction ({wait:.1f} s)"
        elif obstacle > 0.3:
            s += "  | obstacle ahead: slowing"
        return s

    def _panel(self, vid, eeg_hist, p_eeg, post, branches, v, d, status, sc, vision,
               committed, obstacle, t):
        img = np.full((H_OUT, W_OUT, 3), 26, np.uint8)
        img[20:20 + VID_H, 20:20 + VID_W] = vid
        # header on video
        _text(img, f"camera (real video)  |  t = {t:4.1f} s  |  junction in {max(d, 0):4.1f} m", (30, 44), 0.6)
        # branch arrows under the video
        y = 20 + VID_H + 18
        _text(img, "vision prior  vs  fused belief (vision x EEG)", (30, y + 10), 0.55, (200, 200, 200))
        for i, b in enumerate(BRANCHES):
            x = 40 + i * 280
            vb = vision.get(b, 0)
            pb = post[branches.index(b)] if b in branches else 0.0
            col = COL[b] if b in branches else (90, 90, 90)
            _text(img, NAMES[b], (x, y + 42), 0.6, col, 2)
            cv2.rectangle(img, (x, y + 52), (x + 220, y + 64), (60, 60, 60), -1)
            cv2.rectangle(img, (x, y + 52), (x + int(220 * vb), y + 64), (130, 130, 130), -1)
            cv2.rectangle(img, (x, y + 72), (x + 220, y + 96), (60, 60, 60), -1)
            cv2.rectangle(img, (x, y + 72), (x + int(220 * pb), y + 96), col, -1)
            tx = x + int(220 * CFG.fusion.commit_p)
            cv2.line(img, (tx, y + 68), (tx, y + 100), (255, 255, 255), 1)
            _text(img, f"vision {vb:.2f}   fused {pb:.2f}", (x, y + 118), 0.45)
            if committed == b:
                cv2.rectangle(img, (x - 6, y + 24), (x + 230, y + 124), (255, 255, 255), 2)
        # right panel
        X0 = 20 + VID_W + 20
        _text(img, "EEG (real, day-2, unseen) C3 / Cz / C4", (X0, 44), 0.5, (200, 200, 200))
        h_tr = 50
        for c in range(3):
            sig = eeg_hist[c]
            ys = 70 + c * h_tr + h_tr // 2 - np.clip(sig / 25.0, -1, 1) * (h_tr // 2 - 4)
            xs = np.linspace(X0, W_OUT - 25, len(sig))
            pts = np.stack([xs, ys], 1).astype(np.int32)
            cv2.polylines(img, [pts], False, (180, 220, 255), 1, cv2.LINE_AA)
            _text(img, ["C3", "Cz", "C4"][c], (X0, 70 + c * h_tr + 14), 0.4)
        wx = int(X0 + (W_OUT - 25 - X0) * 0.5)
        cv2.rectangle(img, (wx, 66), (W_OUT - 25, 70 + 3 * h_tr), (0, 200, 255), 1)
        _text(img, "2 s window -> EEGNet", (wx + 4, 68 + 3 * h_tr + 14), 0.4, (0, 200, 255))
        y = 250
        _text(img, "decoder output (calibrated)", (X0, y), 0.5, (200, 200, 200))
        for i, c in enumerate(("left", "right", "rest")):
            _bar(img, X0 + 80, y + 14 + i * 24, 200, 16, p_eeg[i], COL[c], f"{c} hand" if c != "rest" else "rest", f"{p_eeg[i]:.2f}")
        y = 350
        _text(img, "chair speed", (X0, y), 0.5, (200, 200, 200))
        _bar(img, X0 + 80, y + 14, 200, 18, v / CFG.motion.v_cruise, (0, 200, 255), "speed", f"{v:.2f} m/s")
        _bar(img, X0 + 80, y + 40, 200, 18, obstacle, (60, 60, 230), "obstacle", f"{obstacle:.2f}")
        y = 440
        _text(img, "status", (X0, y), 0.5, (200, 200, 200))
        words, line = status.split(" "), ""
        rows = []
        for wd in words:
            if cv2.getTextSize(line + " " + wd, FONT, 0.55, 1)[0][0] > W_OUT - X0 - 30:
                rows.append(line); line = wd
            else:
                line = (line + " " + wd).strip()
        rows.append(line)
        for i, r in enumerate(rows[:3]):
            _text(img, r, (X0, y + 26 + i * 24), 0.55, (255, 255, 255), 1)
        _text(img, f"target (hidden from chair): {NAMES[sc.target]}", (X0, 560), 0.45, (150, 150, 150))
        _text(img, "REAL: video, vision model, EEG, decoder, fusion", (X0, 640), 0.42, (150, 220, 150))
        _text(img, "SIMULATED: chair motion & distance (no depth sensor)", (X0, 662), 0.42, (150, 180, 255))
        _text(img, "NeuroNav MVP", (X0, 700), 0.6, (255, 255, 255), 2)
        return img


SCENES = [
    Scene("pexels_5203511", "L", "the user wants to take the opening on the LEFT"),
    Scene("pexels_36718656", "S", "the user wants to keep going STRAIGHT (cart and person ahead)"),
    Scene("pexels_5203511_mirror", "R", "the user wants to take the opening on the RIGHT (mirrored clip)"),
]


def render(subject: int = 3, seed: int = 0, out: Path | None = None, scenes=SCENES) -> Path:
    out = out or OUT / "demo" / f"neuronav_demo_A{subject:02d}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_OUT, H_OUT))
    chosen = OUT / "benchmark" / "chosen_bnci.json"         # same settings as the benchmark
    if chosen.exists():
        cfg = json.loads(chosen.read_text()).get(f"A{subject:02d}")
        if cfg:
            CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = cfg
    r = Renderer(subject, seed)
    r.title_card(writer, [("NeuroNav MVP", 1.4, (255, 255, 255)),
                          ("camera finds the paths  +  brain picks one  +  speed follows confidence", 0.8, (210, 210, 210)),
                          ("real corridor video, real EEG decoded live, simulated chair motion", 0.7, (160, 200, 255))], 3.0)
    results = [r.scene(writer, sc, i + 1) for i, sc in enumerate(scenes)]
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
    tmp.unlink(missing_ok=True)
    (out.with_suffix(".json")).write_text(json.dumps(results, indent=1, default=float))
    return out


def dry_run(subject: int, seed: int, scenes=SCENES) -> list[dict]:
    """Run the demo logic without drawing; returns the per-scene outcomes."""
    chosen = OUT / "benchmark" / "chosen_bnci.json"
    cfg = json.loads(chosen.read_text()).get(f"A{subject:02d}") if chosen.exists() else None
    if cfg:
        CFG.fusion.evidence_scale, CFG.fusion.hazard, CFG.fusion.commit_p = cfg
    r = Renderer(subject, seed, dry=True)
    out = []
    for i, sc in enumerate(scenes):
        res = r.scene(None, sc, i + 1)
        res.pop("log")
        out.append(res)
    return out
