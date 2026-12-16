"""Find the drivable paths in a camera frame and give each a probability.

Model: SegFormer-B0 trained on ADE20K (150 indoor/outdoor classes). It labels every pixel;
we use: floor (walkable), door (side openings / rooms), and any object standing on the
floor (person, cart, chair, sign...) as an obstacle.

From the label map we compute, per frame:
  p_S  straight: does walkable floor continue toward the vanishing point?
  p_L  left / p_R right: is there a door/opening that touches the floor on that side?
       (the nearest opening per side counts most; size and nearness raise the confidence)
  obstacle: how much of the drivable corridor right in front of the chair is blocked.

These are *heuristic* confidences (hand-set curves, not trained on labelled junctions).
That is a stated limitation of the MVP; a learned branch detector is listed as future work.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DATA

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
FLOOR = [3, 28, 52, 6, 11]          # floor, rug, path, road, sidewalk
DOOR = [14, 58]                     # door, screen door
STRUCTURE = [0, 1, 5, 8, 18, 22, 27, 36, 38, 42, 43, 82, 85, 134, 139, 144, 147, 148] + FLOOR + DOOR  # wall, ceiling, window, lights, signs...
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


@dataclass
class FrameVision:
    p: np.ndarray            # (3,) probabilities that L, S, R exist
    obstacle: float          # 0..1 how blocked the path right ahead is
    vp_x: float              # estimated vanishing point x (0..1)
    openings: list           # [(side, x0, y0, x1, y1, conf)] in 0..1 image coords
    seg: np.ndarray          # small label map (for drawing)


class Segmenter:
    def __init__(self, device: str = "cpu"):
        import torch
        from transformers import SegformerForSemanticSegmentation
        self.torch = torch
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            MODEL_ID, cache_dir=str(DATA / "models"), use_safetensors=True).eval().to(device)
        self.device = device

    def __call__(self, bgr: np.ndarray, out_hw=(180, 320)) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = (cv2.resize(rgb, (512, 512)) / 255.0 - MEAN) / STD
        t = self.torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device)
        with self.torch.no_grad():
            logits = self.model(pixel_values=t).logits
            logits = self.torch.nn.functional.interpolate(logits, size=out_hw, mode="bilinear")
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def _sig(x, k, x0):
    return float(1.0 / (1.0 + np.exp(-k * (x - x0))))


def analyze(seg: np.ndarray) -> FrameVision:
    h, w = seg.shape
    floor = np.isin(seg, FLOOR)
    door = np.isin(seg, DOOR)
    obj = ~np.isin(seg, STRUCTURE)

    # vanishing point x ~ centre of the farthest floor pixels
    rows = np.where(floor.any(1))[0]
    if len(rows) == 0:
        return FrameVision(np.array([0.05, 0.05, 0.05]), 1.0, 0.5, [], seg)
    y_top = rows.min()
    far = floor[y_top:y_top + max(3, h // 30)]
    vp_x = float(np.where(far.any(0))[0].mean() / w)

    # straight: how far up the image (toward the horizon) the centre floor reaches
    c0, c1 = int((vp_x - 0.08) * w), int((vp_x + 0.08) * w)
    band = floor[:, max(0, c0):min(w, c1)]
    band_rows = np.where(band.mean(1) > 0.15)[0]
    reach = (h - band_rows.min()) / h if len(band_rows) else 0.0
    p_s = _sig(reach, 14.0, 0.30)

    # side openings: door components that touch the floor (dilated) on each side of the VP
    floor_d = cv2.dilate(floor.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(door.astype(np.uint8), 8)
    openings, best = [], {"L": 0.0, "R": 0.0}
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.002 * h * w:
            continue
        comp = lab == i
        if not (comp & floor_d).any():
            continue                                   # a door high on the wall is not reachable
        side = "L" if cent[i][0] / w < vp_x else "R"
        nearness = (y + bh) / h                         # lower in the image = closer
        size = area / (h * w)
        conf = _sig(size, 90.0, 0.025) * (0.4 + 0.6 * nearness)
        openings.append((side, x / w, y / h, (x + bw) / w, (y + bh) / h, conf))
        best[side] = 1 - (1 - best[side]) * (1 - conf)  # several openings -> more evidence
    p = np.array([best["L"], p_s, best["R"]], float).clip(0.02, 0.98)

    # obstacle: objects inside the drivable corridor in the lower part of the image
    y0 = int(0.55 * h)
    cols = np.where(floor[y0:].any(0))[0]
    if len(cols):
        lo, hi = np.percentile(cols, [10, 90]).astype(int)
        roi_obj, roi_floor = obj[y0:, lo:hi + 1], floor[y0:, lo:hi + 1]
        blocked = roi_obj.sum() / max(1, roi_obj.sum() + roi_floor.sum())
        rows_obj = np.where(roi_obj.any(1))[0]
        closeness = (rows_obj.max() + y0) / h if len(rows_obj) else 0.0
        obstacle = float(np.clip(blocked * 1.6 * (0.5 + 0.5 * closeness), 0, 1))
    else:
        obstacle = 1.0
    return FrameVision(p, obstacle, vp_x, openings, seg)


def process_video(path: Path, out: Path, step: int = 2, mirror: bool = False, seg_model=None):
    """Run the vision pipeline on every `step`-th frame and cache the results (npz)."""
    seg_model = seg_model or Segmenter()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    probs, obst, vps, segs, idx, opens = [], [], [], [], [], []
    i = 0
    ema = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        if i % step == 0:
            fv = analyze(seg_model(frame))
            ema = fv.p if ema is None else 0.7 * ema + 0.3 * fv.p      # temporal smoothing
            probs.append(ema.copy()); obst.append(fv.obstacle); vps.append(fv.vp_x)
            segs.append(fv.seg); idx.append(i); opens.append(fv.openings)
        i += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, probs=np.array(probs), obstacle=np.array(obst), vp_x=np.array(vps),
                        seg=np.array(segs), frame_idx=np.array(idx), fps=fps, n_frames=i,
                        mirror=mirror, openings=np.array(opens, dtype=object))
    return out
