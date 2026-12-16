"""Monte-Carlo Dropout inference and temperature scaling."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _enable_dropout(model: nn.Module) -> None:
    model.eval()  # BatchNorm uses running statistics
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()  # dropout stays stochastic


@torch.no_grad()
def mc_logits(model: nn.Module, x: np.ndarray | torch.Tensor, passes: int = 30, batch: int = 256,
              max_rows: int = 512) -> np.ndarray:
    """Return logits of shape (passes, n, classes). passes=1 with dropout off = deterministic.

    Each forward call sees at most `max_rows` inputs (trials x passes): activation memory grows with
    rows x channels x samples, and 30 passes x 256 four-second trials needed ~11 GB for EEGNet."""
    xt = torch.as_tensor(x, dtype=torch.float32)
    batch = max(1, min(batch, max_rows // max(1, passes)))
    if passes <= 1:
        model.eval()
        return np.stack([np.concatenate([model(xt[i:i + batch]).numpy() for i in range(0, len(xt), batch)])])
    _enable_dropout(model)
    chunks = []
    for i in range(0, len(xt), batch):
        xb = xt[i:i + batch]
        rep = xb.repeat(passes, 1, 1)                       # (passes*b, C, T): one forward call
        chunks.append(model(rep).numpy().reshape(passes, len(xb), -1))
    out = np.concatenate(chunks, axis=1)
    model.eval()
    return out


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def summarize(logits: np.ndarray, temperature: float = 1.0) -> dict[str, np.ndarray]:
    """logits (passes, n, K) -> mean probs, predictive entropy, mutual information (normalised to [0,1])."""
    p = softmax(logits / temperature)                      # (P, n, K)
    mean = p.mean(0)
    k = mean.shape[-1]
    ent = -(mean * np.log(mean + 1e-12)).sum(-1) / np.log(k)
    exp_ent = -(p * np.log(p + 1e-12)).sum(-1).mean(0) / np.log(k)
    return {"probs": mean, "entropy": ent, "mutual_info": ent - exp_ent}


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    """Fit a single temperature on validation logits (n, K) by minimising NLL (Guo et al., 2017)."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(log_t.exp().item(), 0.05, 20.0))
