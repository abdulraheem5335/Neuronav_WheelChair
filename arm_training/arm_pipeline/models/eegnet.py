"""EEGNet (Lawhern et al., 2018, J. Neural Eng. 15:056013), PyTorch implementation.

Temporal conv (F1 filters, kernel = fs/2) -> depthwise spatial conv (D per filter, max-norm 1)
-> avg-pool 4 -> dropout -> separable conv (F2) -> avg-pool 8 -> dropout -> dense (max-norm 0.25).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from arm_pipeline.models.registry import register


class _MaxNormConv2d(nn.Conv2d):
    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class _MaxNormLinear(nn.Linear):
    def __init__(self, *args, max_norm: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class EEGNet(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, n_classes: int, fs: float,
                 F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.5,
                 kernel_s: float = 0.5, sep_kernel_s: float = 0.0625):
        super().__init__()
        k1 = int(round(kernel_s * fs)) | 1           # odd length keeps 'same' padding symmetric
        k2 = int(round(sep_kernel_s * fs)) | 1
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            _MaxNormConv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, k2), padding=(0, k2 // 2), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_feat = self._features(torch.zeros(1, n_channels, n_samples)).shape[1]
        self.classifier = _MaxNormLinear(n_feat, n_classes, max_norm=0.25)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block2(self.block1(x.unsqueeze(1)))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._features(x))


@register("eegnet")
def _build(n_channels, n_samples, n_classes, fs, **hp):
    return EEGNet(n_channels, n_samples, n_classes, fs, **hp)
