"""Causal, stateful signal conditioning shared by offline training and online streaming.

Every stage here is *chunk-invariant*: feeding a signal in one block or in many small
chunks gives identical output (tested in tests/test_preprocessing.py). That property is
what guarantees the model sees the same data in training and in the live pipeline.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy import signal


class SentinelHold:
    """Replace amplifier fill values (BCI IV 2a uses -1600 uV) by holding the last good sample.

    Interpolation would need future samples, so it cannot be used online; sample-and-hold can.
    """

    def __init__(self, threshold_uv: float = -1000.0):
        self.threshold = threshold_uv
        self.last_good: np.ndarray | None = None

    def reset(self) -> None:
        self.last_good = None

    def process(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: (channels, samples) in uV. Returns (cleaned, bad_mask[samples])."""
        bad = (x <= self.threshold).any(axis=0)
        if not bad.any():
            if x.shape[1]:
                self.last_good = x[:, -1].copy()
            return x, bad
        last = self.last_good if self.last_good is not None else np.zeros(x.shape[0], x.dtype)
        # forward-fill: index of the most recent good sample (or -1 = use carried state)
        idx = np.where(~bad, np.arange(x.shape[1]), -1)
        idx = np.maximum.accumulate(idx)
        padded = np.concatenate([last[:, None], x], axis=1)  # column 0 = carried last-good
        out = padded[:, idx + 1]
        self.last_good = out[:, -1].copy()
        return out, bad


class CausalBandpass:
    """Butterworth band-pass as second-order sections, applied causally with carried state."""

    def __init__(self, fs: float, low: float, high: float, order: int = 4):
        self.sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
        self._zi_unit = signal.sosfilt_zi(self.sos)  # (n_sections, 2)
        self.zi: np.ndarray | None = None

    def reset(self) -> None:
        self.zi = None

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] == 0:
            return x
        if self.zi is None:
            # steady state for a constant input equal to the first sample -> no start-up step
            self.zi = self._zi_unit[:, None, :] * x[:, 0][None, :, None]  # (sec, ch, 2)
        y, self.zi = signal.sosfilt(self.sos, x, axis=1, zi=self.zi)
        return y


class ExponentialMovingStandardizer:
    """Per-channel exponential moving standardisation (Schirrmeister et al., 2017), causal.

    mean_t = a*x_t + (1-a)*mean_{t-1};  var_t = a*(x_t-mean_t)^2 + (1-a)*var_{t-1}
    Both recursions are first-order IIR filters, so they are vectorised with lfilter.
    Initial state is fixed (mean 0, var = prior) so the result does not depend on chunking.
    """

    def __init__(self, factor: float = 1e-3, eps: float = 1e-4, prior_var: float = 100.0):
        self.a = factor
        self.eps = eps
        self.prior_var = prior_var
        self.mean_zi: np.ndarray | None = None
        self.var_zi: np.ndarray | None = None

    def reset(self) -> None:
        self.mean_zi = None
        self.var_zi = None

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] == 0:
            return x
        a = self.a
        b, den = [a], [1.0, -(1.0 - a)]
        if self.mean_zi is None:
            self.mean_zi = np.zeros((x.shape[0], 1))
            self.var_zi = np.full((x.shape[0], 1), (1.0 - a) * self.prior_var)
        mean, self.mean_zi = signal.lfilter(b, den, x, axis=1, zi=self.mean_zi)
        var, self.var_zi = signal.lfilter(b, den, (x - mean) ** 2, axis=1, zi=self.var_zi)
        return (x - mean) / np.maximum(np.sqrt(var), self.eps)


@dataclass
class PreprocessConfig:
    fs: float = 250.0
    low: float = 4.0
    high: float = 40.0
    order: int = 4
    ems_factor: float = 1e-3
    sentinel_uv: float = -1000.0


class Preprocessor:
    """Sentinel hold -> causal band-pass -> exponential moving standardisation."""

    def __init__(self, cfg: PreprocessConfig | None = None):
        self.cfg = cfg or PreprocessConfig()
        self.sentinel = SentinelHold(self.cfg.sentinel_uv)
        self.bandpass = CausalBandpass(self.cfg.fs, self.cfg.low, self.cfg.high, self.cfg.order)
        self.ems = ExponentialMovingStandardizer(self.cfg.ems_factor)

    def reset(self) -> None:
        self.sentinel.reset()
        self.bandpass.reset()
        self.ems.reset()

    def process(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: (channels, samples) raw uV. Returns (standardised float32, bad-sample mask)."""
        x = np.asarray(x, dtype=np.float64)
        clean, bad = self.sentinel.process(x)
        y = self.ems.process(self.bandpass.process(clean))
        return y.astype(np.float32), bad

    def get_state(self) -> dict:
        return copy.deepcopy({
            "last_good": self.sentinel.last_good,
            "bp_zi": self.bandpass.zi,
            "mean_zi": self.ems.mean_zi,
            "var_zi": self.ems.var_zi,
        })

    def set_state(self, state: dict) -> None:
        state = copy.deepcopy(state)
        self.sentinel.last_good = state["last_good"]
        self.bandpass.zi = state["bp_zi"]
        self.ems.mean_zi = state["mean_zi"]
        self.ems.var_zi = state["var_zi"]
