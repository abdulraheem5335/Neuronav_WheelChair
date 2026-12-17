"""Which ways are open? Paths from the depth camera, confirmed by SegFormer's floor.

The MVP's rule (neuronav/vision.py) calls a door that touches the floor a side path. A closed door
then counts as a path and a side corridor without a door is missed. Here a side path is a gap in the
side wall that the chair fits through:

  1. depth image -> points around the chair (camera height and tilt are known)
  2. for every image column: where does the line of sight end? -> the two corridor walls (heading corrected)
  3. a side is open where the line of sight passes through the wall's plane and ends well behind it
  4. the gap must be wide enough for the chair and have floor in it (flat in the depth image, and labelled
     floor by SegFormer). A door only matters through its geometry: closed = wall, open = gap.
  5. straight on is open if the corridor goes on behind the side paths

Numpy only. Distances in metres; x forwards from the camera, y to the left, z above the floor.
Known limits: range of the depth camera, glass doors (depth looks through them), one corridor direction at a time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CAM_H, CAM_PITCH, HFOV = 1.20, 0.12, 1.40      # the chair's camera (model.py)
MAX_RANGE = 8.0                                # m, deeper readings are not used (real depth cameras get poor there)
NOISE = 0.005                                  # sd = NOISE * depth^2: 2 % at 4 m, like a stereo depth camera
MIN_GAP = 0.90                                 # m, the chair is 0.66 m wide
BEHIND = 0.25                                  # m behind the wall's plane before a line of sight counts as passing it


@dataclass
class Gap:
    side: str            # "L" or "R"
    x0: float            # along the wall, m ahead of the camera
    x1: float
    depth: float         # how far one can see behind the wall's plane
    floor: float         # 0..1, share of the ground in the gap that SegFormer calls floor
    conf: float


@dataclass
class Paths:
    p: np.ndarray                              # (3,) confidence that L, S, R are open
    gaps: list = field(default_factory=list)
    walls: tuple = (None, None)                # lateral distance of the left and right wall
    end: float = 0.0                           # free distance straight ahead
    yaw: float = 0.0                           # heading of the corridor relative to the camera


def add_noise(depth: np.ndarray, rng, k: float = NOISE) -> np.ndarray:
    """What a real stereo depth camera would add to Gazebo's perfect depth."""
    d = np.where(np.isfinite(depth), depth, 0.0)
    return np.where(np.isfinite(depth), d + rng.normal(0, 1, depth.shape) * k * d ** 2, np.inf)


def _sig(x, k, x0):
    return float(1.0 / (1.0 + np.exp(-np.clip(k * (x - x0), -50, 50))))


def points(depth: np.ndarray):
    """Depth image (h, w), distance along the optical axis -> x, y, z of every pixel."""
    h, w = depth.shape
    f = w / 2 / np.tan(HFOV / 2)
    d = np.where(np.isfinite(depth) & (depth > 0.1) & (depth < MAX_RANGE * 1.15), depth, np.nan)
    right = (np.arange(w) - (w - 1) / 2)[None] / f * d
    up = -(np.arange(h) - (h - 1) / 2)[:, None] / f * d
    c, s = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    return d * c + up * s, -right, -d * s + up * c + CAM_H


def sight_ends(x, y, z):
    """Per image column: (x, y) where the line of sight ends at body height, and whether it ended in range."""
    h, w = x.shape
    ray = -(np.arange(w) - (w - 1) / 2) / (w / 2 / np.tan(HFOV / 2)) / np.cos(CAM_PITCH)     # y per m of x, at mid height
    body = (z > 0.3) & (z < 1.8) & (x < MAX_RANGE)
    xb = np.where(body, x, np.nan)
    n = body.sum(0)
    ex = np.full(w, MAX_RANGE)
    ok = n >= 6
    if ok.any():
        ex[ok] = np.nanpercentile(xb[:, ok], 25, axis=0)
    ey = np.where(ok, 0.0, ex * ray)
    if ok.any():
        yb = np.where(body & (np.abs(x - ex[None]) < 0.4), y, np.nan)
        cnt = np.isfinite(yb[:, ok]).sum(0)
        ey[ok] = np.where(cnt > 0, np.nansum(yb[:, ok], axis=0) / np.maximum(cnt, 1), ex[ok] * ray[ok])
    return ex, ey, ok


def corridor(ex, ey, ok):
    """Heading of the corridor and the lateral position of its walls (None if not seen)."""
    if ok.sum() < 20:
        return 0.0, None, None
    bins = np.arange(-3.0, 3.01, 0.1)
    x, y = ex[ok], ey[ok]
    wt = np.gradient(x) if len(x) > 2 else np.ones_like(x)      # metres of wall per column, so near and far count alike
    wt = np.clip(np.abs(wt), 0.02, 0.3)
    best = (-1.0, 0.0)
    for a in np.deg2rad(np.arange(-16, 16.1, 1.0)):
        yr = -np.sin(a) * x + np.cos(a) * y
        s = float((np.histogram(yr, bins, weights=wt)[0] ** 2).sum()) * (1 - 0.05 * abs(a))
        best = max(best, (s, a))
    a = best[1]
    yr = -np.sin(a) * x + np.cos(a) * y

    def wall(sign):
        v, u = yr * sign, (yr * sign > 0.75) & (yr * sign < 3.0)
        if u.sum() < 6:
            return None
        h, e = np.histogram(v[u], np.arange(0.75, 3.05, 0.1), weights=wt[u])
        h = h + 0.5 * np.r_[h[1:], 0] + 0.5 * np.r_[0, h[:-1]]
        strong = np.where(h >= 0.5 * h.max())[0]
        if h.max() < 0.4:
            return None
        c = e[strong[0]] + 0.05                                     # the nearest strong one: the corridor's own wall
        near = u & (np.abs(v - c) < 0.15)
        return float(np.median(v[near])) if near.any() else float(c)
    return a, wall(1), wall(-1)


def analyze(depth: np.ndarray, floor: np.ndarray | None = None, last: tuple = (1.2, 1.2)) -> Paths:
    """depth (h, w) in m; floor (h, w) bool, SegFormer's floor pixels (None: depth alone);
    last: the walls seen before, used at a junction so close that no side wall is in the picture."""
    x, y, z = points(depth)
    ex, ey, ok = sight_ends(x, y, z)
    a, wl, wr = corridor(ex, ey, ok)
    if wl is None and wr is None:
        a, (wl, wr) = 0.0, last
    c, s = np.cos(a), np.sin(a)
    hx, hy = c * ex + s * ey, -s * ex + c * ey
    px, py = c * x + s * y, -s * x + c * y
    ground = np.abs(z) < 0.06 + 0.02 * np.nan_to_num(x, nan=9.0)
    # a wall that is out of sight (a big opening right there): corridors are symmetric enough to borrow 2.4 m
    wl_, wr_ = wl if wl is not None else max(0.5, 2.4 - wr), wr if wr is not None else max(0.5, 2.4 - wl)
    gaps, best = [], {"L": 0.02, "R": 0.02}
    for side, sign, yw in (("L", 1, wl_), ("R", -1, wr_)):
        v = hy * sign
        with np.errstate(all="ignore"):
            xc = np.where(v > 0.05, yw * hx / v, np.inf)            # where this line of sight crosses the wall's plane
        crosses = xc < min(MAX_RANGE, 12)
        is_open = crosses & (v > yw + BEHIND)
        shut = (np.abs(v - yw) <= BEHIND) & (v > 0.05)
        pos = np.where(shut, hx, xc)
        use = np.where(is_open | shut)[0]
        use = use[np.argsort(pos[use])]
        k = 0
        while k < len(use):
            if not is_open[use[k]]:
                k += 1
                continue
            e = k                                                   # extend, ignoring one stray column at a time
            while e + 1 < len(use) and (is_open[use[e + 1]] or (e + 2 < len(use) and is_open[use[e + 2]])):
                e += 1
            run = use[k:e + 1]
            run = run[is_open[run]]
            # edges of the gap: half way to the wall seen before and behind it
            x0 = float(pos[run].min() if k == 0 else (pos[run].min() + pos[use[k - 1]]) / 2)
            x1 = float(pos[run].max() if e + 1 >= len(use) else (pos[run].max() + min(pos[use[e + 1]], pos[run].max() + 0.5)) / 2)
            cut = k == 0 and x0 < yw / np.tan(HFOV / 2) + 0.35       # it begins outside the picture: wider than it looks
            if len(run) >= 3 and x1 - x0 > 0.4:
                behind = float(np.percentile(v[run], 85) - yw)
                g = ground & (py * sign > yw + 0.1) & (py * sign < yw + 2.0) & (px > x0 - 0.1) & (px < x1 + 1.5)
                seen = int(g.sum())
                fl = 0.0 if seen < 12 else (1.0 if floor is None else float(floor[g].mean()))
                conf = _sig(x1 - x0, 10.0, MIN_GAP - 0.35 if cut else MIN_GAP - 0.1) * _sig(behind, 12.0, 0.38) * (0.25 + 0.75 * _sig(fl, 12.0, 0.35))
                gaps.append(Gap(side, x0, x1, behind, fl, conf))
                best[side] = max(best[side], conf)
            k = e + 1
    lane = np.abs(hy) < 0.5 * min(wl_, wr_)                         # (a person standing aside does not close the way)
    end = float(np.median(hx[lane])) if lane.any() else 0.0
    solid = [g for g in gaps if g.conf > 0.5]
    need = min(max([3.5] + [g.x1 + 1.5 for g in solid]), MAX_RANGE - 1.0)
    p = np.array([best["L"], _sig(end, 3.0, need), best["R"]]).clip(0.02, 0.98)
    return Paths(p, gaps, (wl, wr), end, float(a))


def project(x, y, z, shape):
    """A point near the chair (m) -> pixel (u, v) in an image of this shape; None if behind the camera."""
    h, w = shape
    f, c, s = w / 2 / np.tan(HFOV / 2), np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    d = x * c - (z - CAM_H) * s
    if d < 0.15:
        return None
    up = x * s + (z - CAM_H) * c
    return (w - 1) / 2 - y / d * f, (h - 1) / 2 - up / d * f


def outline(g: Gap, r: Paths, shape, height: float = 2.0, last: tuple = (1.2, 1.2)):
    """The gap's corners in the picture: floor near, floor far, top far, top near."""
    sign, k = (1, 0) if g.side == "L" else (-1, 1)
    yw = sign * (r.walls[k] if r.walls[k] is not None else last[k])
    c, s = np.cos(r.yaw), np.sin(r.yaw)
    out = []
    for x, z in ((max(g.x0, 0.3), 0), (g.x1, 0), (g.x1, height), (max(g.x0, 0.3), height)):
        out.append(project(c * x - s * yw, s * x + c * yw, z, shape))
    return None if any(q is None for q in out) else np.array(out)
