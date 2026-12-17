"""Unit and verification tests for layout, SDF models, live_files, fusion, and archived runs."""
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from neuronav.config import CFG
from neuronav.fusion import BranchFusion, speed
from neuronav_wheelchair import layout, live_files, model


@dataclass
class _DummyJunction:
    dist: float
    branches: tuple
    vision: dict
    target: str


def _sample_route():
    return [
        _DummyJunction(12.0, ("L", "S"), {"L": 0.9, "S": 0.9}, "L"),
        _DummyJunction(12.0, ("S", "R"), {"S": 0.9, "R": 0.9}, "R"),
        _DummyJunction(12.0, ("L", "S", "R"), {"L": 0.9, "S": 0.9, "R": 0.9}, "S"),
    ]


def test_layout_deterministic_and_valid_sdf():
    r = _sample_route()
    lay1 = layout.build(r, seed=0, obstacles=True)
    lay2 = layout.build(r, seed=0, obstacles=True)
    assert lay1.cells == lay2.cells
    assert lay1.finish == lay2.finish
    assert len(lay1.junctions) == 3

    sdf_open = layout.world_sdf(lay1, sensors=True, doors="open")
    sdf_mixed = layout.world_sdf(lay1, sensors=True, doors="mixed")
    assert sdf_open == layout.world_sdf(lay2, sensors=True, doors="open")
    # Both worlds parse as valid XML
    ET.fromstring(sdf_open)
    ET.fromstring(sdf_mixed)


def test_wheelchair_sdf_has_required_sensors():
    sdf = model.wheelchair_sdf(camera=True, laser=True)
    root = ET.fromstring(sdf)
    sensor_types = {el.attrib.get("type") for el in root.findall(".//sensor")}
    assert "gpu_lidar" in sensor_types
    assert "rgbd_camera" in sensor_types


def test_live_files_atomic_write_leaves_no_temp(tmp_path):
    target = tmp_path / "status.json"
    live_files.put_json(target, {"state": "parked", "v": 0.0})
    assert json.loads(target.read_text()) == {"state": "parked", "v": 0.0}
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


def test_legacy_branch_fusion_and_speed_braking_bounds():
    prior = np.array([0.25, 0.25, 0.50])
    bf = BranchFusion({"L": 0.90, "S": 0.95, "R": 0.05}, prior)
    # R < min_vision (0.15) must be excluded from candidate branches (FR-20 / FR-27)
    assert bf.branches == ["L", "S"]
    # Straight must not commit when far from junction (> 1.5 m)
    for _ in range(10):
        post = bf.update(np.array([0.02, 0.02, 0.96]), dist=5.0)
    assert abs(post.sum() - 1.0) < 1e-6
    assert bf.committed is None
    # Speed never exceeds v_cruise (1.0 m/s), respects braking curve, and scales by 60% at obstacle=1.0
    for d in (8.0, 4.0, 1.5, 0.8, 0.6):
        v = speed(post, committed=False, dist=d, obstacle=0.0, pace=True)
        brake_cap = np.sqrt(2 * CFG.motion.a_brake * max(d - CFG.motion.d_safe, 0.0))
        assert 0.0 <= v <= CFG.motion.v_cruise + 1e-9
        assert v <= brake_cap + 1e-9
    v_clear = speed(post, committed=True, dist=5.0, obstacle=0.0)
    v_blocked = speed(post, committed=True, dist=5.0, obstacle=1.0)
    assert np.isclose(v_blocked, 0.4 * v_clear)


def test_archived_gazebo_runs_meet_schema_and_safety_bounds():
    runs_dir = Path(__file__).resolve().parents[4] / "outputs" / "gazebo"
    files = sorted(runs_dir.glob("*.json"))
    assert len(files) >= 5, "expected archived Gazebo run logs"
    required = {"subject", "method", "vision", "junction_acc", "time", "stops",
                "safety_stops", "min_clearance_m", "junctions", "trace"}
    for f in files:
        data = json.loads(f.read_text())
        assert required.issubset(data.keys()), f"{f.name} missing keys"
        assert data["min_clearance_m"] >= 0.20, f"{f.name} violated NFR-06 clearance: {data['min_clearance_m']}"
        # Trace column 7 is v_cmd (m/s); verify NFR-07 speed cap <= 1.0 m/s (with small float tolerance)
        v_cmds = [row[7] for row in data["trace"] if row[7] is not None]
        assert max(v_cmds) <= 1.01, f"{f.name} exceeded 1.0 m/s speed cap: {max(v_cmds)}"
