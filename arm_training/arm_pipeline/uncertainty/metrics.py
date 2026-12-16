"""Classification and uncertainty-quality metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score


def classification_metrics(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    return {
        "accuracy": float((pred == y).mean()),
        "kappa": float(cohen_kappa_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "confusion": confusion_matrix(y, pred, labels=list(range(probs.shape[1]))).tolist(),
    }


def ece(y: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability(y: np.ndarray, probs: np.ndarray, bins: int = 10) -> dict:
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    out = {"bin_center": [], "accuracy": [], "confidence": [], "count": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out["bin_center"].append(float((lo + hi) / 2))
        out["accuracy"].append(float(correct[m].mean()) if m.any() else None)
        out["confidence"].append(float(conf[m].mean()) if m.any() else None)
        out["count"].append(int(m.sum()))
    return out


def risk_coverage(y: np.ndarray, probs: np.ndarray, uncertainty: np.ndarray) -> dict:
    """Accept the most certain predictions first; accuracy of the accepted set vs. coverage."""
    order = np.argsort(uncertainty)
    correct = (probs.argmax(1) == y)[order]
    n = len(y)
    cov = np.arange(1, n + 1) / n
    acc = np.cumsum(correct) / np.arange(1, n + 1)
    idx = np.unique(np.linspace(0, n - 1, 50).astype(int))
    return {"coverage": cov[idx].tolist(), "accuracy": acc[idx].tolist(),
            "aurc": float(np.mean(1 - acc))}  # area under risk-coverage (lower is better)


def error_detection_auroc(y: np.ndarray, probs: np.ndarray, uncertainty: np.ndarray) -> float | None:
    wrong = probs.argmax(1) != y
    if wrong.all() or not wrong.any():
        return None
    return float(roc_auc_score(wrong, uncertainty))


def uncertainty_report(y: np.ndarray, summary: dict, flags: dict[str, np.ndarray] | None = None) -> dict:
    probs, ent = summary["probs"], summary["entropy"]
    rep = {
        **classification_metrics(y, probs),
        "ece": ece(y, probs),
        "reliability": reliability(y, probs),
        "risk_coverage": risk_coverage(y, probs, ent),
        "auroc_error_entropy": error_detection_auroc(y, probs, ent),
        "mean_entropy": float(ent.mean()),
    }
    for name, mask in (flags or {}).items():
        mask = np.asarray(mask, bool)
        if mask.any() and (~mask).any():
            rep[f"entropy_{name}_vs_clean"] = [float(ent[mask].mean()), float(ent[~mask].mean())]
            rep[f"accuracy_{name}_vs_clean"] = [float((probs.argmax(1) == y)[mask].mean()),
                                                float((probs.argmax(1) == y)[~mask].mean())]
    return rep
