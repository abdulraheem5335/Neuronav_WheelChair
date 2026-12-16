"""Network definitions of the arm's models, as trained on Kaggle (max-norm rules are training-only, left out).

EEGNet, ShallowConvNet and EEG-TCNet are ports of Altaheri/EEG-ATCNet, ATCNet is braindecode's, and
TCFormer is the official module (Altaheri/TCFormer, commit 701a361) in tcformer_src/.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def bn(c, keras=True):
    return nn.BatchNorm2d(c, momentum=0.01, eps=1e-3) if keras else nn.BatchNorm2d(c, momentum=0.1, eps=1e-5)

def glorot_(m):
    for mod in m.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

class EEGNetBlock(nn.Module):
    """ATCNet repo `EEGNet(input_layer, F1, kernLength, D, Chans, dropout)` helper. Input (B, 1, C, T)."""
    def __init__(self, F1=8, kern=64, D=2, chans=22, dropout=0.25):
        super().__init__()
        F2 = F1 * D
        self.conv = nn.Conv2d(1, F1, (1, kern), padding="same", bias=False); self.bn1 = bn(F1)
        self.depth = nn.Conv2d(F1, F1 * D, (chans, 1), groups=F1, bias=False); self.bn2 = bn(F2)
        self.pool1 = nn.AvgPool2d((1, 8)); self.drop1 = nn.Dropout(dropout)
        self.sep_d = nn.Conv2d(F2, F2, (1, 16), padding="same", groups=F2, bias=False)
        self.sep_p = nn.Conv2d(F2, F2, 1, bias=False); self.bn3 = bn(F2)
        self.pool2 = nn.AvgPool2d((1, 8)); self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.bn1(self.conv(x))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.depth(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.sep_p(self.sep_d(x))))))
        return x                                  # (B, F2, 1, T')

class EEGNet(nn.Module):
    """ATCNet repo `EEGNet_classifier` (F1=8, D=2, kernLength=64, dropout 0.25, Dense max_norm 0.25)."""
    def __init__(self, n_ch=22, n_t=1125, n_cls=4):
        super().__init__()
        self.block = EEGNetBlock(8, 64, 2, n_ch, 0.25)
        with torch.no_grad():
            n = self.block(torch.zeros(1, 1, n_ch, n_t)).numel()
        self.dense = nn.Linear(n, n_cls)
        glorot_(self)

    def forward(self, x):
        return self.dense(self.block(x.unsqueeze(1)).flatten(1))

class ShallowConvNet(nn.Module):
    """ATCNet repo `ShallowConvNet` (Schirrmeister 2017 at 250 Hz): conv(1,25)x40 -> conv(C,1)x40 -> BN ->
    square -> avgpool(1,75)/15 -> log(clip) -> dropout 0.5 -> Dense (max_norm 0.5); conv max_norm 2."""
    def __init__(self, n_ch=22, n_t=1125, n_cls=4):
        super().__init__()
        self.c1 = nn.Conv2d(1, 40, (1, 25))
        self.c2 = nn.Conv2d(40, 40, (n_ch, 1), bias=False)
        self.bn = bn(40, keras=False)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15)); self.drop = nn.Dropout(0.5)
        with torch.no_grad():
            n = self._features(torch.zeros(1, 1, n_ch, n_t)).numel()
        self.dense = nn.Linear(n, n_cls)
        glorot_(self)
    def _features(self, x):
        x = self.bn(self.c2(self.c1(x)))
        return self.drop(torch.log(torch.clamp(self.pool(x * x), 1e-7, 1e4)))

    def forward(self, x):
        return self.dense(self._features(x.unsqueeze(1)).flatten(1))

class CausalConv1d(nn.Conv1d):
    def __init__(self, cin, cout, k, d):
        super().__init__(cin, cout, k, dilation=d); self.left = (k - 1) * d
    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))

class TCNBlock(nn.Module):
    """ATCNet repo `TCN_block` (no regulariser): causal Conv1D he_uniform, BN, act, dropout, residual."""
    def __init__(self, in_dim, depth=2, k=4, filters=12, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            d = 2 ** i
            cin = in_dim if i == 0 else filters
            self.layers.append(nn.ModuleList([CausalConv1d(cin, filters, k, d), nn.BatchNorm1d(filters, momentum=0.01, eps=1e-3),
                                              CausalConv1d(filters, filters, k, d), nn.BatchNorm1d(filters, momentum=0.01, eps=1e-3)]))
        self.proj = nn.Conv1d(in_dim, filters, 1) if in_dim != filters else None
        self.drop = nn.Dropout(dropout)
        for layer in self.layers:
            for m in (layer[0], layer[2]):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu"); nn.init.zeros_(m.bias)
    def forward(self, x):                         # x (B, F, T)
        out = x
        for i, (c1, b1, c2, b2) in enumerate(self.layers):
            h = self.drop(F.elu(b1(c1(out))))
            h = self.drop(F.elu(b2(c2(h))))
            res = self.proj(out) if (i == 0 and self.proj is not None) else out
            out = F.elu(h + res)
        return out

class EEGTCNet(nn.Module):
    """ATCNet repo `EEGTCNet` defaults: EEGNet(F1=8, D=2, kernLength=32, dropout 0.2) + TCN(depth 2, k 4,
    12 filters, dropout 0.3, elu) -> last time step -> Dense (max_norm 0.25)."""
    def __init__(self, n_ch=22, n_t=1125, n_cls=4):
        super().__init__()
        self.eeg = EEGNetBlock(8, 32, 2, n_ch, 0.2)
        self.tcn = TCNBlock(16, 2, 4, 12, 0.3)
        self.dense = nn.Linear(12, n_cls)
        for m in list(self.eeg.modules()) + [self.dense] + ([self.tcn.proj] if self.tcn.proj is not None else []):
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.eeg(x.unsqueeze(1)).squeeze(2)       # (B, 16, T')
        return self.dense(self.tcn(h)[:, :, -1])

def make_atcnet(n_ch=22, n_t=1125, n_cls=4):
    """braindecode 2.1.0 ATCNet with the official settings: F1 16, D 2, kernel 64, pools 8/7, dropout 0.3,
    5 windows, MHA, TCN depth 2/kernel 4/32 filters/dropout 0.3, ELU, average fusion; dense max-norm 0.25 and
    conv max-norm 0.6 as in the official Keras code."""
    if "torchaudio" not in sys.modules and importlib.util.find_spec("torchaudio") is None:
        # braindecode imports these names at load time; ATCNet never calls them
        ta = types.ModuleType("torchaudio")
        ta.__path__ = []
        ta.transforms = types.ModuleType("torchaudio.transforms")
        ta.functional = types.ModuleType("torchaudio.functional")
        ta.transforms.Resample = None
        for name in ("filtfilt", "lfilter", "resample", "fftconvolve", "melscale_fbanks"):
            setattr(ta.functional, name, None)
        sys.modules.update({"torchaudio": ta, "torchaudio.transforms": ta.transforms,
                            "torchaudio.functional": ta.functional})
    from braindecode.models import ATCNet
    m = ATCNet(n_chans=n_ch, n_outputs=n_cls, n_times=n_t, sfreq=250, conv_max_norm_const=0.6)
    m.l2_groups = m.source_optimizer_param_groups(conv_weight_decay=0.009, dense_weight_decay=0.5)
    return m


def make_tcformer(n_cls=4):
    root = str(Path(__file__).resolve().parent / "tcformer_src")
    if root not in sys.path:
        sys.path.insert(0, root)
    if "models.classification_module" not in sys.modules:       # its training wrapper needs pytorch-lightning; not used here
        stub = types.ModuleType("models.classification_module")
        stub.ClassificationModule = nn.Module
        sys.modules["models.classification_module"] = stub
    from models.tcformer import TCFormerModule
    return TCFormerModule(n_channels=22, n_classes=n_cls, F1=32, temp_kernel_lengths=(20, 32, 64), d_group=16, D=2,
                          pool_length_1=8, pool_length_2=7, dropout_conv=0.4, use_group_attn=True, q_heads=4,
                          kv_heads=2, trans_depth=5, trans_dropout=0.4, tcn_depth=2, kernel_length_tcn=4, dropout_tcn=0.3)


BUILDERS = {"EEGNet": EEGNet, "ShallowConvNet": ShallowConvNet, "EEGTCNet": EEGTCNet, "ATCNet": make_atcnet,
            "TCFormer": make_tcformer}
