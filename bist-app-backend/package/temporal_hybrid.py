"""Causal dilated convolutions, recurrent attention and a separate context branch."""
import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(width, width * 2, 3, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(.08)

    def forward(self, x):
        z = F.pad(x.transpose(1, 2), (self.pad, 0))
        z = F.glu(self.conv(z), dim=1).transpose(1, 2)
        return self.norm(x + self.drop(z))


class TemporalHybrid(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.tcn = nn.Sequential(nn.Linear(8,width),
                                 *(CausalBlock(width,d) for d in [1,2,4,8]))
        self.gru = nn.GRU(width, width, batch_first=True)
        self.attention = nn.Linear(width,1)
        self.context = nn.Sequential(nn.Linear(14,16), nn.SiLU(), nn.Dropout(.1))
        self.output = nn.Sequential(nn.Linear(width*2+16,48), nn.SiLU(), nn.Dropout(.1), nn.Linear(48,3))

    def forward(self, x, context):
        states, _ = self.gru(self.tcn(x))
        weights = self.attention(states).softmax(dim=1)
        pooled = (states * weights).sum(dim=1)
        # Never conflate a neutral observation and an unavailable publication.
        clean = torch.nan_to_num(context, nan=0.).clamp(-5,5)
        available = torch.isfinite(context).float()
        summary = self.context(torch.cat([clean, available],dim=1))
        return self.output(torch.cat([pooled,states[:,-1],summary], dim=1))
