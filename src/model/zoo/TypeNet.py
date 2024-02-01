import torch
from torch import nn, Tensor
from torch.nn import BatchNorm1d, LSTM


class TypeNet(nn.Module):

    def __init__(self, feature_emb_dim, output_dim, between_lstm_dropout=.5, link_LSTMs=True, **kwargs):
        super().__init__()
        self.batch_norm_1 = BatchNorm1d(feature_emb_dim)
        self.lstm_1 = LSTM(feature_emb_dim, output_dim, dropout=between_lstm_dropout,
                           batch_first=True)
        self.batch_norm_2 = BatchNorm1d(output_dim)
        self.link_LSTMs = link_LSTMs
        self.lstm_2 = LSTM(output_dim, output_dim, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        x = torch.permute(x, (0, 2, 1))
        x = self.batch_norm_1(x)
        x = torch.permute(x, (0, 2, 1))

        # x dim: [batch_size, seq_len, output_dim]
        # h/c dim: [lstm_layers (1), batch_size, output_dim]
        x, (h, c) = self.lstm_1(x)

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
