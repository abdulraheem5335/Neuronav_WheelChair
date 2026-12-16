import numpy as np

from arm_pipeline.preprocessing.alignment import ea_apply, ea_reference, trial_covariances
from arm_pipeline.preprocessing.filters import PreprocessConfig, Preprocessor, SentinelHold

RNG = np.random.default_rng(0)


def _signal(n=5000, c=4):
    x = RNG.normal(0, 10, (c, n)) + 50.0  # DC offset to exercise start-up handling
    x[:, 1200:1300] = -1600.0             # BCI IV 2a style fill value
    return x


def _chunked(pre, x, sizes):
    outs, i = [], 0
    while i < x.shape[1]:
        s = sizes[len(outs) % len(sizes)]
        outs.append(pre.process(x[:, i:i + s])[0])
        i += s
    return np.concatenate(outs, axis=1)


def test_offline_equals_online_chunked():
    """The core guarantee: one block == many small chunks (training == live pipeline)."""
    x = _signal()
    full = Preprocessor().process(x)[0]
    online = _chunked(Preprocessor(), x, [1, 7, 25, 62, 250])
    np.testing.assert_allclose(full, online, rtol=1e-5, atol=1e-5)


def test_causal_future_does_not_change_past():
    x = _signal()
    y = x.copy()
    y[:, 3000:] = RNG.normal(0, 100, y[:, 3000:].shape)
    a = Preprocessor().process(x)[0]
    b = Preprocessor().process(y)[0]
    np.testing.assert_array_equal(a[:, :3000], b[:, :3000])
    assert not np.allclose(a[:, 3000:], b[:, 3000:])


def test_state_snapshot_resume_is_exact():
    x = _signal()
    full = Preprocessor().process(x)[0]
    pre = Preprocessor()
    pre.process(x[:, :2000])
    state = pre.get_state()
    pre2 = Preprocessor()
    pre2.set_state(state)
    np.testing.assert_allclose(pre2.process(x[:, 2000:])[0], full[:, 2000:], rtol=1e-5, atol=1e-5)


def test_sentinel_is_held_and_flagged():
    x = np.array([[1.0, 2.0, -1600.0, -1600.0, 5.0]])
    out, bad = SentinelHold().process(x)
    np.testing.assert_array_equal(out, [[1.0, 2.0, 2.0, 2.0, 5.0]])
    np.testing.assert_array_equal(bad, [False, False, True, True, False])


def test_sentinel_hold_across_chunks():
    s = SentinelHold()
    s.process(np.array([[3.0]]))
    out, _ = s.process(np.array([[-1600.0, 4.0]]))
    np.testing.assert_array_equal(out, [[3.0, 4.0]])


def test_sentinel_does_not_ring_into_later_data():
    """A -1600 uV step would make the IIR filter ring for seconds; holding must prevent it."""
    clean = RNG.normal(0, 10, (2, 4000))
    dirty = clean.copy()
    dirty[:, 1000:1100] = -1600.0
    a = Preprocessor().process(clean)[0][:, 1600:]
    b = Preprocessor().process(dirty)[0][:, 1600:]
    assert np.abs(a - b).max() < 0.5  # standardised units; the unheld step gives errors >> 1


def test_ea_makes_mean_covariance_identity():
    mix = RNG.normal(size=(6, 6))
    x = np.einsum("cd,ndt->nct", mix, RNG.normal(size=(50, 6, 300))).astype(np.float32)
    r = ea_reference(x)
    mean_cov = trial_covariances(ea_apply(x, r).astype(np.float64)).mean(0)
    np.testing.assert_allclose(mean_cov, np.eye(6), atol=1e-3)


def test_bandpass_removes_out_of_band():
    cfg = PreprocessConfig()
    t = np.arange(10000) / cfg.fs
    low = np.sin(2 * np.pi * 1.0 * t)[None]   # 1 Hz: outside 4-40 Hz
    mid = np.sin(2 * np.pi * 10.0 * t)[None]  # 10 Hz: inside
    from arm_pipeline.preprocessing.filters import CausalBandpass
    bp = CausalBandpass(cfg.fs, cfg.low, cfg.high)
    assert np.std(bp.process(low)[:, 5000:]) < 0.05
    bp.reset()
    assert np.std(bp.process(mid)[:, 5000:]) > 0.6
