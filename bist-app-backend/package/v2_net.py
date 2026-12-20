"""50-step LSTM with a classification head and an auxiliary next-close regression."""
from torch import nn


class SequenceModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.recurrent = nn.LSTM(size, 50, num_layers=4, batch_first=True, dropout=.02)
        self.head = nn.Sequential(nn.LayerNorm(50), nn.Linear(50, 4))

    def forward(self, x):
        output, _ = self.recurrent(x)
        return self.head(output[:, -1])
