from typing import Callable, List, Optional, Type, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from src.model.zoo.Embedding import AaltoEmbedding
from src.model.zoo.Perceptron import StaticMLPBlockRecSkip


class LittleConvs(nn.Module):
    """
    Conv1d with features channel.

    """

    def __init__(self, seq_len, num_features: int, output_dim: int, **kwargs):
        super().__init__()

        chan_1 = 8
        chan_2 = 16
        chan_3 = 32
        chan_comb = chan_1 + chan_2 + chan_3
        f_conv_channels = chan_comb * 2

        pooling_size = 3
        pool_out = seq_len // pooling_size
        f_conv_out = pool_out - 1

        self.convs = nn.ModuleList([
            nn.Conv1d(num_features, chan_1, 1, padding=0),
            nn.Conv1d(num_features, chan_2, 3, padding=1),
            nn.Conv1d(num_features, chan_3, 5, padding=2)
        ])
        self.pool = nn.MaxPool1d(pooling_size)
        self.final_conv = nn.Conv1d(chan_comb, f_conv_channels, 2)
        self.fc = nn.Linear(f_conv_channels * f_conv_out, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 1)
        x = torch.cat([conv(x) for conv in self.convs], dim=1)
        x = F.gelu(x)
        x = self.pool(x)
        x = self.final_conv(x)
        x = F.gelu(x)
        x = x.flatten(start_dim=1)
        x = self.fc(x)
        return x


class LittleConvsMLP(nn.Module):
    """
    Conv1d with features channel.

    """

    def __init__(self, seq_len, num_features: int, output_dim: int, **kwargs):
        super().__init__()

        chan_1 = 8
        chan_2 = 16
        chan_3 = 32
        chan_comb = chan_1 + chan_2 + chan_3
        f_conv_channels = chan_comb * 2

        pooling_size = 3
        pool_out = seq_len // pooling_size
        f_conv_out = pool_out - 1

        self.convs = nn.ModuleList([
            nn.Conv1d(num_features, chan_1, 1, padding=0),
            nn.Conv1d(num_features, chan_2, 3, padding=1),
            nn.Conv1d(num_features, chan_3, 5, padding=2)
        ])
        # mehr conv layer, kein max pool
        # research question stellen -> beantworten
        self.pool = nn.MaxPool1d(pooling_size)
        self.final_conv = nn.Conv1d(chan_comb, f_conv_channels, 2)
        self.descriptor = StaticMLPBlockRecSkip(f_conv_channels * f_conv_out, 2, 0.1, F.gelu)
        self.fc = nn.Linear(f_conv_channels * f_conv_out, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 1)
        x = torch.cat([conv(x) for conv in self.convs], dim=1)
        x = F.gelu(x)
        x = self.pool(x)
        x = self.final_conv(x)
        x = F.gelu(x)
        x = x.flatten(start_dim=1)
        x = self.descriptor(x)
        x = self.fc(x)
        return x


class AaltoEmbMiniConv(nn.Module):

    def __init__(self, seq_len, output_dim: int, **kwargs):
        super().__init__()

        self.embeddings = AaltoEmbedding()
        self.cnn = LittleConvsMLP(seq_len, self.embeddings.output_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embeddings(x)
        x = self.cnn(x)
        return x


class MoreConvs(nn.Module):
    """
    Conv1d with features channel.

    """

    def __init__(self, seq_len, num_features: int, output_dim: int, **kwargs):
        super().__init__()

        chan_1 = 8
        chan_2 = 16
        chan_3 = 32
        chan_4 = 64
        chan_5 = 128
        chan_comb = chan_1 + chan_2 + chan_3 + chan_4 + chan_5
        f_conv_channels = chan_comb * 2

        pooling_size = 3
        pool_out = seq_len // pooling_size
        f_conv_out = pool_out - 1

        self.convs = nn.ModuleList([
            nn.Conv1d(num_features, chan_1, 1, padding=0),
            nn.Conv1d(num_features, chan_2, 3, padding=1),
            nn.Conv1d(num_features, chan_3, 5, padding=2),
            nn.Conv1d(num_features, chan_4, 7, padding=3),
            nn.Conv1d(num_features, chan_5, 9, padding=4)
        ])
        self.pool = nn.MaxPool1d(pooling_size)
        self.final_conv = nn.Conv1d(chan_comb, f_conv_channels, 2)
        # self.descriptor = StaticMLPBlockRecSkip(f_conv_channels * f_conv_out, 5, 0.1, F.gelu)
        self.fc = nn.Linear(f_conv_channels * f_conv_out, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 1)
        x = torch.cat([conv(x) for conv in self.convs], dim=1)
        x = F.gelu(x)
        x = self.pool(x)
        x = self.final_conv(x)
        x = F.gelu(x)
        x = x.flatten(start_dim=1)
        # x = self.descriptor(x)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    model = MoreConvs(30, num_features=5, output_dim=128)
    t = torch.randn(64, 30, 5)
    y = model(t)
    print(y.shape)
