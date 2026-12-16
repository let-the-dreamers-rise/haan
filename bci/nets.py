"""EEGNet (Lawhern et al. 2018) and a CBraMod fine-tuning wrapper."""
import sys

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """EEGNet-8,2 written with plain layers so FX static int8 quantization can trace it."""

    def __init__(self, n_ch, n_times, n_classes, fs, F1=8, D=2, F2=16, drop=0.25):
        super().__init__()
        k1, k2 = fs // 2, max(fs // 8, 4)
        self.block = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop),
            nn.Conv2d(F1 * D, F1 * D, (1, k2), padding=(0, k2 // 2), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(drop),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_feat = self.block(torch.zeros(1, 1, n_ch, n_times)).shape[1]
        self.fc = nn.Linear(n_feat, n_classes)

    def forward(self, x):  # x: (B, C, T)
        return self.fc(self.block(x.unsqueeze(1)))


class CBraModClassifier(nn.Module):
    """Pretrained CBraMod backbone + the repo's 'all_patch_reps' 3-layer head.

    Input: (B, C, T) in microvolts / 100, T a multiple of 200 (1 s patches at 200 Hz).
    """

    def __init__(self, src_dir, weights_path, n_ch, n_patches, n_classes, dropout=0.1):
        super().__init__()
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from models.cbramod import CBraMod  # from github.com/wjq-learning/CBraMod

        self.backbone = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800,
                                seq_len=30, n_layer=12, nhead=8)
        if weights_path:
            state = torch.load(weights_path, map_location="cpu")
            self.backbone.load_state_dict(state)
        self.backbone.proj_out = nn.Identity()
        d = n_ch * n_patches * 200
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d, n_patches * 200), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(n_patches * 200, 200), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(200, n_classes),
        )

    def forward(self, x):
        b, c, t = x.shape
        return self.head(self.backbone(x.reshape(b, c, t // 200, 200)))
