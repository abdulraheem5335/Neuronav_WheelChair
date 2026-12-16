"""Euclidean Alignment (He & Wu, 2019): unsupervised per-subject domain adaptation.

R = mean of trial covariances of one subject; every trial X is replaced by R^{-1/2} X.
After alignment the subject's mean covariance is the identity, which makes subjects
statistically comparable. Only *unlabelled* data are needed to compute R.
"""
from __future__ import annotations

import numpy as np


def trial_covariances(x: np.ndarray) -> np.ndarray:
    """x: (trials, channels, samples) -> (trials, channels, channels)."""
    return np.einsum("nct,ndt->ncd", x, x) / x.shape[-1]


def inv_sqrtm_spd(r: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    w, v = np.linalg.eigh(r)
    w = np.maximum(w, eps)
    return (v * (1.0 / np.sqrt(w))) @ v.T


def ea_reference(x: np.ndarray) -> np.ndarray:
    """Return R^{-1/2} computed from unlabelled trials/windows of one subject."""
    r = trial_covariances(x.astype(np.float64)).mean(axis=0)
    return inv_sqrtm_spd(r).astype(np.float32)


def ea_apply(x: np.ndarray, r_inv_sqrt: np.ndarray) -> np.ndarray:
    """Align (trials, C, T) or (C, T) data with a precomputed R^{-1/2}."""
    return np.matmul(r_inv_sqrt, x).astype(np.float32)
