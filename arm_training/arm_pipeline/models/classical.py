"""Classical baseline: CSP + LDA (one-vs-rest CSP filters for 4 classes), own implementation.

Classical models are scikit-learn style (fit / predict_proba on (trials, C, T)) and are
evaluated through the same protocols as the deep models (training/protocols.py).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from arm_pipeline.preprocessing.alignment import trial_covariances


class CSP:
    """One-vs-rest Common Spatial Patterns with log-variance features."""

    def __init__(self, n_filters: int = 4, reg: float = 1e-6):
        self.n_filters = n_filters  # per class (half from each end of the spectrum)
        self.reg = reg
        self.filters_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CSP":
        covs = trial_covariances(x.astype(np.float64))
        covs /= np.trace(covs, axis1=1, axis2=2)[:, None, None]
        c = covs.shape[1]
        filters = []
        for k in np.unique(y):
            ca = covs[y == k].mean(0)
            cb = covs[y != k].mean(0)
            w, v = eigh(ca, ca + cb + self.reg * np.eye(c))
            order = np.argsort(w)
            half = self.n_filters // 2
            pick = np.concatenate([order[:half], order[-(self.n_filters - half):]])
            filters.append(v[:, pick].T)
        self.filters_ = np.concatenate(filters)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = np.einsum("fc,nct->nft", self.filters_, x)
        var = z.var(axis=2)
        return np.log(var / var.sum(axis=1, keepdims=True))


class CSPLDA:
    def __init__(self, n_filters: int = 4):
        self.csp = CSP(n_filters)
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CSPLDA":
        self.lda.fit(self.csp.fit(x, y).transform(x), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.lda.predict_proba(self.csp.transform(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(1)
