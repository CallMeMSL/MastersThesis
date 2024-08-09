import torch
from torch import nn, Tensor
import torch.nn.functional as F

from src.model.zoo.Perceptron import StaticMLPBlockRecSkip


class TypeNetMLP(nn.Module):

    def __init__(self, num_features, output_dim, between_lstm_dropout=.5, **kwargs):
        super().__init__()
        self.rnn = TypeNet(num_features, output_dim, between_lstm_dropout, **kwargs)
        mlp_dim_size = 960
        self.adjust = nn.Linear(output_dim, mlp_dim_size)
        self.mlp = StaticMLPBlockRecSkip(mlp_dim_size, 5, .1, nn.GELU)
        self.final = nn.Linear(mlp_dim_size, output_dim)

    def forward(self, x):
        x = self.rnn(x)
        x = self.adjust(x)
        x = F.gelu(x)
        x = self.mlp(x)
        x = F.gelu(x)
        x = self.final(x)
        return x


class TypeNet(nn.Module):

    def __init__(self, num_features, output_dim, between_lstm_dropout=.5, link_LSTMs=True, **kwargs):
        super().__init__()
        self.batch_norm_1 = nn.BatchNorm1d(num_features)
        self.lstm_1 = nn.LSTM(num_features, output_dim, batch_first=True)
        self.batch_norm_2 = nn.BatchNorm1d(output_dim)
        self.dp = nn.Dropout(between_lstm_dropout)
        self.link_LSTMs = link_LSTMs
        self.lstm_2 = nn.LSTM(output_dim, output_dim, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        x = torch.permute(x, (0, 2, 1))
        x = self.batch_norm_1(x)
        x = torch.permute(x, (0, 2, 1))

        # x dim: [batch_size, seq_len, output_dim]
        # h/c dim: [lstm_layers (1), batch_size, output_dim]
        x, (h, c) = self.lstm_1(x)
        x = self.dp(x)

        link = (h, c) if self.link_LSTMs else None

        x = torch.permute(x, (0, 2, 1))
        x = self.batch_norm_2(x)
        x = torch.permute(x, (0, 2, 1))

        x, _ = self.lstm_2(x, link)
        x = x[:, -1, :]  # output on last time-step
        return x


if __name__ == '__main__':
    data = torch.randn((63, 30, 5))
    net = TypeNet(5, 128, link_LSTMs=True)
    o = net(data)
    print(o.shape)
