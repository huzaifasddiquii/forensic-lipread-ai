"""The lip reader: 3D convolutions watch the lips move, a two-way LSTM reads the whole clip."""
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from text import VOCAB


class LipReader(nn.Module):
    """extras=False gives the plain model from the project brief. extras=True adds BatchNorm and
    dropout to the same layers, which makes training steadier and overfitting smaller."""

    def __init__(self, extras=True, dropout=0.3):
        super().__init__()
        norm = nn.BatchNorm3d if extras else lambda channels: nn.Identity()
        drop = dropout if extras else 0.0
        self.front = nn.Sequential(                 # 3D convolutions see motion over time
            nn.Conv3d(1, 32, (3, 5, 5), padding=(1, 2, 2)), norm(32), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, (3, 5, 5), padding=(1, 2, 2)), norm(64), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.AdaptiveAvgPool3d((None, 4, 8)))     # keep every frame, shrink each picture to 4 x 8
        self.drop = nn.Dropout(drop)
        self.rnn = nn.LSTM(64 * 4 * 8, 256, 2, batch_first=True, bidirectional=True, dropout=drop)
        self.out = nn.Linear(512, len(VOCAB) + 1)   # 27 characters + 1 blank

    def forward(self, x, lengths=None):             # x: (batch, 1, frames, 50, 100)
        f = self.front(x).permute(0, 2, 1, 3, 4).flatten(2)     # (batch, frames, 2048)
        f = self.drop(f)
        if lengths is None:
            f = self.rnn(f)[0]
        else:                                       # clips of different length: ignore the padding
            packed = pack_padded_sequence(f, lengths.cpu(), batch_first=True, enforce_sorted=False)
            f = pad_packed_sequence(self.rnn(packed)[0], batch_first=True, total_length=x.shape[2])[0]
        return self.out(self.drop(f)).log_softmax(-1)           # (batch, frames, 28)
