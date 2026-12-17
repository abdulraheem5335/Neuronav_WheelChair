"""Unit tests for neuronav_wheelchair.path_finder (FR-15, FR-16, NFR-18)."""
import numpy as np

from neuronav_wheelchair import path_finder as pf


def _raycast_corridor(w=160, h=90, half_w=1.2, end_x=10.0, left_gap=None, right_gap=None):
    """Render an exact synthetic depth map and floor mask for a 2.4 m wide indoor corridor."""
    f = w / 2.0 / np.tan(pf.HFOV / 2.0)
    u = np.arange(w)[None, :] - (w - 1) / 2.0
    v = -(np.arange(h)[:, None] - (h - 1) / 2.0)
    # Ray direction in camera frame (forward=1, right=u/f, up=v/f) rotated to chair frame (x fwd, y left, z up)
    c, s = np.cos(pf.CAM_PITCH), np.sin(pf.CAM_PITCH)
    dx = c + (v / f) * s
    dy = -(u / f) * np.ones((h, 1))
    dz = -s + (v / f) * c

    # Intersect with floor (z = 0), ceiling (z = 2.6), end wall (x = end_x), and side walls (y = +/- half_w)
    depth = np.full((h, w), np.inf, dtype=np.float32)

    # Floor
    t_floor = np.where(dz < -1e-6, -pf.CAM_H / dz, np.inf)
    t_floor = np.where(t_floor > 0.1, t_floor, np.inf)
    depth = np.minimum(depth, t_floor)

    # Ceiling
    t_ceil = np.where(dz > 1e-6, (2.6 - pf.CAM_H) / dz, np.inf)
    t_ceil = np.where(t_ceil > 0.1, t_ceil, np.inf)
    depth = np.minimum(depth, t_ceil)

    # End wall
    t_end = np.where(dx > 1e-6, end_x / dx, np.inf)
    t_end = np.where(t_end > 0.1, t_end, np.inf)
    depth = np.minimum(depth, t_end)

    # Left wall (y = +half_w), optional gap x in (x0, x1) opening to y = +half_w + 2.4
    t_l = np.where(dy > 1e-6, half_w / dy, np.inf)
    x_l = t_l * dx
    if left_gap is not None:
        in_gap = (x_l >= left_gap[0]) & (x_l <= left_gap[1])
        t_l_far = np.where(dy > 1e-6, (half_w + 2.4) / dy, np.inf)
        t_l = np.where(in_gap, t_l_far, t_l)
    t_l = np.where(t_l > 0.1, t_l, np.inf)
    depth = np.minimum(depth, t_l)

    # Right wall (y = -half_w), optional gap
    t_r = np.where(dy < -1e-6, -half_w / dy, np.inf)
    x_r = t_r * dx
    if right_gap is not None:
        in_gap = (x_r >= right_gap[0]) & (x_r <= right_gap[1])
        t_r_far = np.where(dy < -1e-6, -(half_w + 2.4) / dy, np.inf)
        t_r = np.where(in_gap, t_r_far, t_r)
    t_r = np.where(t_r > 0.1, t_r, np.inf)
    depth = np.minimum(depth, t_r)

    # Optical-axis depth d = t (since camera ray forward component = 1)
    floor_mask = np.abs(depth - t_floor) < 0.05
    return depth.astype(np.float32), floor_mask


def test_straight_corridor_no_false_side_paths():
    dep, fl = _raycast_corridor(end_x=10.0)
    res = pf.analyze(dep, fl)
    assert res.p[1] > 0.70, f"expected open straight corridor, got {res.p}"
    assert res.p[0] < 0.25 and res.p[2] < 0.25, f"unexpected side path false positive: {res.p}"
    assert res.walls[0] is not None and abs(res.walls[0] - 1.2) < 0.15
    assert res.walls[1] is not None and abs(res.walls[1] - 1.2) < 0.15


def test_left_side_corridor_detected_with_floor():
    dep, fl = _raycast_corridor(end_x=10.0, left_gap=(2.2, 4.4))
    res = pf.analyze(dep, fl)
    assert res.p[0] > 0.70, f"expected left path detected, got {res.p}"
    assert res.p[1] > 0.60, f"expected straight open, got {res.p}"
    assert res.p[2] < 0.25, f"expected right closed, got {res.p}"
    assert any(g.side == "L" and g.conf > 0.70 for g in res.gaps)


def test_narrow_slit_rejected_as_untraversable():
    # A 0.35 m gap is too narrow for a 0.66 m wheelchair (MIN_GAP = 0.90 m)
    dep, fl = _raycast_corridor(end_x=10.0, right_gap=(3.0, 3.35))
    res = pf.analyze(dep, fl)
    assert res.p[2] < 0.40, f"narrow 0.35 m recess should not pass as path: {res.p}"


def test_dead_end_closes_straight_branch():
    dep, fl = _raycast_corridor(end_x=2.2)
    res = pf.analyze(dep, fl)
    assert res.p[1] < 0.30, f"dead end at 2.2 m should close straight: {res.p}"


def test_stereo_noise_scales_quadratically_and_preserves_inf():
    rng = np.random.default_rng(42)
    d_near = np.full((100, 100), 2.0, dtype=np.float32)
    d_far = np.full((100, 100), 4.0, dtype=np.float32)
    sd_near = np.std(pf.add_noise(d_near, rng) - d_near)
    sd_far = np.std(pf.add_noise(d_far, rng) - d_far)
    # 4^2 / 2^2 = 4x standard deviation
    assert 3.3 < sd_far / sd_near < 4.7
    assert np.isinf(pf.add_noise(np.array([[np.inf]], dtype=np.float32), rng)[0, 0])


def test_project_and_outline_geometry():
    # Behind camera returns None
    assert pf.project(-1.0, 0.0, 1.0, (270, 480)) is None
    # Point ahead projects inside frame
    uv = pf.project(3.0, 0.0, 1.0, (270, 480))
    assert uv is not None and 0 <= uv[0] < 480 and 0 <= uv[1] < 270
    # Confirmed gap produces a 4-corner quadrilateral
    dep, fl = _raycast_corridor(end_x=10.0, left_gap=(2.2, 4.4))
    res = pf.analyze(dep, fl)
    gap = next(g for g in res.gaps if g.side == "L" and g.conf > 0.5)
    quad = pf.outline(gap, res, (270, 480))
    assert quad is not None and quad.shape == (4, 2)
