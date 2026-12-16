"""Integration tests against the real dataset (skipped if data/ is absent)."""
import numpy as np
import pytest

from arm_pipeline.data import bci2a

pytestmark = pytest.mark.skipif(not bci2a.GDF_DIR.exists() or not bci2a.LABEL_DIR.exists(),
                                reason="BCI IV 2a data not present")


@pytest.fixture(scope="module")
def rec_t():
    return bci2a.load_recording(1, "T")


def test_recording_structure(rec_t):
    assert rec_t.fs == 250.0
    assert rec_t.eeg.shape[0] == 22 and rec_t.eog.shape[0] == 3
    assert len(rec_t.labels) == 288
    assert np.bincount(rec_t.labels).tolist() == [72, 72, 72, 72]
    assert np.all(rec_t.cue - rec_t.trial_start == 500)  # cue 2 s after trial start
    assert rec_t.rejected.sum() == 15                     # verified count for A01T


def test_evaluation_session_labels():
    rec = bci2a.load_recording(1, "E")
    assert np.bincount(rec.labels).tolist() == [72, 72, 72, 72]


def test_a04t_without_rest_runs_loads():
    rec = bci2a.load_recording(4, "T")
    assert len(rec.labels) == 288 and rec.rejected.sum() == 26


def test_epochs_and_state_snapshots(rec_t):
    cfg = bci2a.EpochConfig()
    proc, bad, states = bci2a.preprocess_recording(rec_t, cfg.preprocess)
    assert proc.shape == rec_t.eeg.shape and np.isfinite(proc).all()
    assert all(s is not None for s in states)
    # resuming from a snapshot reproduces the continuous result exactly
    from arm_pipeline.preprocessing.filters import Preprocessor
    i = 100
    a = int(rec_t.trial_start[i])
    pre = Preprocessor(cfg.preprocess)
    pre.set_state(states[i])
    seg = pre.process(rec_t.eeg[:, a:a + 1500])[0]
    np.testing.assert_allclose(seg, proc[:, a:a + 1500], rtol=1e-5, atol=1e-5)
