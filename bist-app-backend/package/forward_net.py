"""Compact single-horizon adaptations of PatchTST and Temporal Fusion Transformer."""
import torch
from torch import nn


class PatchClassifier(nn.Module):
    """Share temporal attention across eight channels, then classify jointly."""
    def __init__(self, channels=8):
        super().__init__()
        self.patch = nn.Linear(10, 16)
        self.pos = nn.Parameter(torch.randn(1, 5, 16) * .02)
        self.encoder = nn.TransformerEncoderLayer(16, 2, 48, dropout=.1, batch_first=True)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * 5 * 16, 64),
                                  nn.GELU(), nn.Dropout(.1), nn.Linear(64, 3))

    def forward(self, x):
        patches = x.transpose(1, 2).reshape(-1, 5, 10)
        z = self.encoder(self.patch(patches) + self.pos)
        return self.head(z.reshape(len(x), -1))


class GatedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width, width), nn.ELU(), nn.Dropout(.1),
                                  nn.Linear(width, 2 * width), nn.GLU())
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.gate(x))


class FusionClassifier(nn.Module):
    """Observed features only. No future covariates or multi-horizon decoder."""
    def __init__(self, channels=8, width=32):
        super().__init__()
        self.select = nn.Sequential(nn.Linear(channels, 24), nn.ELU(),
                                    nn.Linear(24, channels), nn.Softmax(-1))
        self.embed = nn.Linear(channels, width)
        self.lstm = nn.LSTM(width, width, batch_first=True)
        self.enrich = GatedResidual(width)
        self.attention = nn.MultiheadAttention(width, 2, dropout=.1, batch_first=True)
        self.head = nn.Sequential(GatedResidual(width), nn.Linear(width, 3))

    def forward(self, x):
        embedded = self.embed(x * self.select(x) * x.shape[-1])
        states, _ = self.lstm(embedded)
        memory = self.enrich(states + embedded)
        last = memory[:, -1:]
        context, _ = self.attention(last, memory, memory, need_weights=False)
        return self.head((last + context).squeeze(1))


NETWORKS = {"patch": PatchClassifier, "fusion": FusionClassifier}
