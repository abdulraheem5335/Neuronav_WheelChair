"""Unit tests for arm_models.commands.CommandGate (FR-21 to FR-26, NFR-09)."""
import numpy as np

from arm_models.commands import CLASSES5, SEEN, THRESHOLD, CommandGate


def _vec(left=0.01, right=0.01, rest=0.01, feet=0.01, tongue=0.01):
    p = np.array([left, right, rest, feet, tongue], dtype=float)
    return p / p.sum()


def test_parked_only_accepts_feet_go():
    # Strong left hand while parked must never issue a movement command
    g = CommandGate()
    for _ in range(3):
        g.add(_vec(left=0.92, rest=0.04))
    res = g.decide("parked")
    assert res["issued"] is False
    assert res["command"] is None

    # Strong feet while parked issues GO once threshold is met
    g.reset()
    g.add(_vec(feet=0.90, rest=0.06))
    res = g.decide("parked")
    assert res["issued"] is True
    assert res["command"] == "GO"
    assert res["p"] >= THRESHOLD


def test_junction_threshold_and_accumulation():
    g = CommandGate()
    paths = {"L": 0.90, "S": 0.90, "R": 0.02}
    # Weak first prompt should be withheld
    g.add(_vec(left=0.35, rest=0.50, feet=0.10))
    r1 = g.decide("junction", paths, near=True)
    assert r1["issued"] is False

    # Repeated strong left prompts accumulate past 0.70 and issue TURN LEFT
    for _ in range(2):
        g.add(_vec(left=0.82, rest=0.10))
    r2 = g.decide("junction", paths, near=True)
    assert r2["issued"] is True
    assert r2["command"] == "TURN LEFT"
    assert abs(sum(r2["posterior"]) - 1.0) < 0.01


def test_camera_blocks_absent_side_branch():
    g = CommandGate()
    # Camera sees straight only; right is closed (< SEEN = 0.30)
    paths = {"L": 0.02, "S": 0.95, "R": 0.05}
    for _ in range(4):
        g.add(_vec(right=0.95, rest=0.02))
    res = g.decide("junction", paths, near=True)
    assert res["issued"] is False
    assert res["heard"] == "right"
    assert "no path" in res["reason"]


def test_rest_never_issues_command():
    g = CommandGate()
    paths = {"L": 0.90, "S": 0.90, "R": 0.90}
    for _ in range(5):
        g.add(_vec(rest=0.88, left=0.03, right=0.03, feet=0.03, tongue=0.03))
    r_park = g.decide("parked")
    r_junc = g.decide("junction", paths, near=True)
    assert r_park["issued"] is False
    assert r_junc["issued"] is False
    assert r_junc["heard"] == "rest"


def test_tongue_issues_stop_at_junction():
    g = CommandGate()
    paths = {"L": 0.02, "S": 0.95, "R": 0.02}
    for _ in range(2):
        g.add(_vec(tongue=0.92, rest=0.04))
    res = g.decide("junction", paths, near=True)
    assert res["issued"] is True
    assert res["command"] == "STOP"


def test_forgetting_allows_user_mind_change():
    g = CommandGate()
    paths = {"L": 0.95, "S": 0.95, "R": 0.95}
    g.add(_vec(left=0.90, rest=0.05))
    assert g.posterior("junction", paths, near=True)[CLASSES5.index("left")] > 0.5
    # User changes intention to right hand
    for _ in range(3):
        g.add(_vec(right=0.90, rest=0.05))
    res = g.decide("junction", paths, near=True)
    assert res["issued"] is True
    assert res["command"] == "TURN RIGHT"


def test_reset_restores_uniform_evidence():
    g = CommandGate()
    g.add(_vec(feet=0.95))
    assert g.n == 1
    g.reset()
    assert g.n == 0
    assert np.allclose(g.ev, np.full(5, 0.2))
    assert SEEN == 0.30 and THRESHOLD == 0.70
