import json

import pytest

from arm_pipeline.data import bci2a
from arm_pipeline.training import protocols
from arm_pipeline.training.protocols import ExperimentConfig, run_experiment
from arm_pipeline.training.trainer import TrainConfig

pytestmark = pytest.mark.skipif(not bci2a.GDF_DIR.exists(), reason="dataset missing")


@pytest.mark.parametrize("val_fraction", [0.2, 0.0])
def test_within_run_writes_artifacts(tmp_path, monkeypatch, val_fraction):
    monkeypatch.setattr(protocols, "RUNS_DIR", tmp_path)
    cfg = ExperimentConfig(subject=1, train=TrainConfig(epochs=2, threads=2), mc_passes=2,
                           val_fraction=val_fraction, model_hp={"dropout": 0.25})
    out = run_experiment(cfg, log=lambda *_: None)
    m = json.loads((out / "metrics.json").read_text())
    assert 0.0 <= m["test"]["accuracy"] <= 1.0
    assert (out / "model.pt").exists() and (out / "predictions.npz").exists()
    assert ("gate_recommendation" in m) == (val_fraction > 0)
    assert m["train"]["epochs_run"] == 2  # fixed epochs, no early stop
