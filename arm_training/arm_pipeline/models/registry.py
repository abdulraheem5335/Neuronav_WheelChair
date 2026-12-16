"""Model registry: every architecture in the study is built through one function.

Register a new model with @register("name"); it must accept
(n_channels, n_samples, n_classes, fs, **hp) and return a torch.nn.Module that maps
(batch, channels, samples) -> logits (batch, n_classes).
"""
from __future__ import annotations

from typing import Callable

import torch.nn as nn

_REGISTRY: dict[str, Callable[..., nn.Module]] = {}


def register(name: str):
    def deco(fn):
        if name in _REGISTRY:
            raise KeyError(f"model '{name}' registered twice")
        _REGISTRY[name] = fn
        return fn
    return deco


def build_model(name: str, n_channels: int, n_samples: int, n_classes: int, fs: float, **hp) -> nn.Module:
    _ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"unknown model '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](n_channels=n_channels, n_samples=n_samples, n_classes=n_classes, fs=fs, **hp)


def available_models() -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY)


def _ensure_loaded() -> None:
    # import model modules for their @register side effects
    from arm_pipeline.models import eegnet  # noqa: F401
