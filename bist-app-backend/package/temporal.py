"""Sequence models over the 20 closes ending at the forecast time."""
import json

import numpy as np
from scipy.special import softmax
import torch
from torch import nn
from safetensors.torch import load_file

from .ensemble import adjust
from .sequence_data import COLUMNS, PRICE, ROOT, STEPS, standardize

FOLDER = ROOT / "saved_models/temporal"
MODES = ("price_gru", "macro_gru", "macro_tcn")


class Temporal(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in MODES:
            raise ValueError(kind)
        self.width = len(PRICE) if kind == "price_gru" else len(COLUMNS)
        self.recurrent = kind.endswith("gru")
        self.project = nn.Sequential(nn.Linear(self.width, 48), nn.LayerNorm(48), nn.GELU())
        if self.recurrent:
            self.net = nn.GRU(48, 48, batch_first=True, num_layers=2, dropout=.2)
        else:
            # Left-only padding keeps every state causal.
            self.net = nn.Sequential(*[nn.Sequential(
                nn.ConstantPad1d((2 * d, 0), 0), nn.Conv1d(48, 48, 3, dilation=d),
                nn.GELU(), nn.Dropout(.1)) for d in (1, 2, 4, 8)])
        self.head = nn.Sequential(nn.Linear(96, 48), nn.GELU(), nn.Dropout(.2), nn.Linear(48, 3))

    def forward(self, x):
        h = self.project(x[:, :, :self.width])
        if self.recurrent:
            z = self.net(h)[0][:, -1]
        else:
            z = self.net(h.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat([h[:, -1], z], dim=1))


def probabilities(logits, frame, prior, power):
    return adjust(softmax(np.asarray(logits, dtype=float), axis=1), frame, prior, 180, power)


class Predictor:
    def __init__(self, folder=FOLDER):
        self.meta = json.loads((folder / "config.json").read_text())
        if self.meta["columns"] != COLUMNS or self.meta["steps"] != STEPS:
            raise ValueError("Sequence feature contract mismatch")
        self.models = {}
        for name in MODES:
            model = Temporal(name)
            model.load_state_dict(load_file(folder / (name + ".safetensors")))
            self.models[name] = model.eval()
        self.weights = np.asarray(self.meta["news_weights"])

    @torch.inference_mode()
    def predict(self, history, tree):
        if len(history) < STEPS:
            raise ValueError("Not enough sequence history")
        x = history[COLUMNS].tail(STEPS).to_numpy()
        x = standardize(x, np.asarray(self.meta["mean"]), np.asarray(self.meta["std"]))
        outputs = {"tree": tree}
        for name, model in self.models.items():
            logits = model(torch.from_numpy(x[None])).numpy()
            outputs[name] = probabilities(logits, history.tail(1), self.meta["prior"], self.meta["power"])
        return sum(outputs[k] * v for k, v in self.meta["mixture"].items())
