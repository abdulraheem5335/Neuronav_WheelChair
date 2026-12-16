"""Training loop shared by every deep model in the study (same budget, same rules)."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class TrainConfig:
    epochs: int = 300
    early_stopping: bool = False  # False: train all epochs, keep the final weights (no noisy selection)
    patience: int = 50            # only used when early_stopping=True
    cosine: bool = True           # cosine learning-rate decay over the epochs
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    label_smoothing: float = 0.1
    seed: int = 0
    threads: int = 4
    device: str = "auto"          # auto | cpu | cuda  (Kaggle/Colab GPU: auto picks cuda)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_crops(x_long: np.ndarray, win: int, rng: np.random.Generator, lo: int, hi: int) -> np.ndarray:
    """Pick one random window per trial whose start lies in [lo, hi] samples of the long epoch."""
    starts = rng.integers(lo, hi + 1, size=len(x_long))
    idx = starts[:, None] + np.arange(win)[None, :]
    return np.take_along_axis(x_long, idx[:, None, :].repeat(x_long.shape[1], 1), axis=2)


def train_model(model: nn.Module, x_train_long: np.ndarray, y_train: np.ndarray,
                x_val: np.ndarray, y_val: np.ndarray, win: int, crop_range: tuple[int, int],
                cfg: TrainConfig, log=print) -> dict:
    """Train with random-crop augmentation for a fixed number of epochs (optionally early stopping).

    x_train_long: (n, C, T_long) epochs; crops of `win` samples starting in crop_range are drawn
    every epoch, so the model learns to classify any window position the online pipeline produces.
    x_val: (n, C, win) fixed windows, or None. Without early stopping the validation set is only
    monitored (and later used for calibration); it never selects weights.
    """
    set_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    rng = np.random.default_rng(cfg.seed)
    dev = resolve_device(cfg.device)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.cosine else None
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    has_val = x_val is not None and len(x_val) > 0
    xv = torch.as_tensor(x_val, dtype=torch.float32, device=dev) if has_val else None
    yv = torch.as_tensor(y_val, dtype=torch.long, device=dev) if has_val else None
    yt_all = torch.as_tensor(y_train, dtype=torch.long, device=dev)
    best = {"loss": np.inf, "epoch": -1, "state": None}
    hist = []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        xt_all = torch.as_tensor(random_crops(x_train_long, win, rng, *crop_range), dtype=torch.float32, device=dev)
        perm = torch.as_tensor(rng.permutation(len(xt_all)), device=dev)
        tr_loss = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            if len(b) < 2:
                continue  # BatchNorm needs >1 sample
            opt.zero_grad()
            loss = loss_fn(model(xt_all[b]), yt_all[b])
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(b)
        if sched is not None:
            sched.step()
        v_loss = v_acc = float("nan")
        if has_val:
            model.eval()
            with torch.no_grad():
                logits = model(xv)
                v_loss = nn.functional.cross_entropy(logits, yv).item()
                v_acc = (logits.argmax(1) == yv).float().mean().item()
        hist.append({"epoch": epoch, "train_loss": tr_loss / len(perm), "val_loss": v_loss, "val_acc": v_acc})
        if cfg.early_stopping and has_val and v_loss < best["loss"]:
            best = {"loss": v_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        if epoch % 25 == 0 or epoch == cfg.epochs - 1:
            log(f"  epoch {epoch:3d} train {tr_loss / len(perm):.3f} val {v_loss:.3f} acc {v_acc:.3f} ({time.time() - t0:.0f}s)")
        if cfg.early_stopping and has_val and epoch - best["epoch"] >= cfg.patience:
            break
    if cfg.early_stopping and best["state"] is not None:
        model.load_state_dict(best["state"])
    else:
        best = {"loss": hist[-1]["val_loss"], "epoch": len(hist) - 1}
    model.to("cpu")  # evaluation, MC-Dropout and the live pipeline run on CPU
    return {"best_epoch": best["epoch"], "best_val_loss": best["loss"], "epochs_run": len(hist),
            "train_seconds": time.time() - t0, "history": hist}
