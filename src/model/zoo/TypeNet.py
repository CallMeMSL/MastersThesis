import torch
from torch import nn, Tensor
import torch.nn.functional as F

from src.model.zoo.Perceptron import StaticMLPBlockRecSkip
from src.model.zoo.masked_batchnorm import MaskedBatchNorm1d


class TypeNetMLP(nn.Module):

    def __init__(self, num_features, output_dim, between_lstm_dropout=.5, **kwargs):
        super().__init__()
        self.rnn = TypeNet(num_features, output_dim, between_lstm_dropout, **kwargs)
        mlp_dim_size = 960
        self.adjust = nn.Linear(output_dim, mlp_dim_size)
        self.mlp = StaticMLPBlockRecSkip(mlp_dim_size, 5, .1, F.gelu)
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

    def __init__(self, num_features, output_dim, seq_len, between_lstm_dropout=.5, link_LSTMs=True, **kwargs):
        super().__init__()
        self.batch_norm_1 = MaskedBatchNorm1d(num_features)
        self.lstm_1 = nn.LSTM(num_features, output_dim, batch_first=True)
        self.batch_norm_2 = MaskedBatchNorm1d(output_dim)
        self.dp = nn.Dropout(between_lstm_dropout)
        self.link_LSTMs = link_LSTMs
        self.lstm_2 = nn.LSTM(output_dim, output_dim, batch_first=True)
        self.seq_len = seq_len
        self._zero_dummy = torch.Tensor([0] * num_features).cuda()

    def forward(self, x: Tensor) -> Tensor:
        lengths = self.calculate_batch_seq_len(x)
        # add masking to the sequence
        lengths, sort_indices = lengths.sort(descending=True, stable=True)
        unsort_indices = calculate_unsort_batch_indices(torch.arange(len(x)), sort_indices)
        x = x[sort_indices]

        x = torch.permute(x, (0, 2, 1))
        mask = (x != 0)[:, 0, :].unsqueeze(dim=-2)
        x = self.batch_norm_1(x, mask)
        x = torch.permute(x, (0, 2, 1))

        x = nn.utils.rnn.pack_padded_sequence(x, lengths=lengths, batch_first=True)
        x, (h, c) = self.lstm_1(x)
        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)
        link = (h, c) if self.link_LSTMs else None

        x = self.dp(x)

        x = torch.permute(x, (0, 2, 1))
        x = self.batch_norm_2(x, mask)
        x = torch.permute(x, (0, 2, 1))

        x = nn.utils.rnn.pack_padded_sequence(x, lengths=lengths, batch_first=True)
        x, _ = self.lstm_2(x, link)
        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        x = x[:, -1, :]  # output on last time-step
        x = x[unsort_indices]
        return x

    def calculate_batch_seq_len(self, batch):
        lengths = []
        for i in range(len(batch)):
            find = (batch[i] == self._zero_dummy).all(dim=1).nonzero()
            if find.shape[0] == 0:
                lengths.append(torch.tensor([self.seq_len]))
            else:
                lengths.append(find[0])
        return torch.concat(lengths)


def calculate_unsort_batch_indices(batch_indices, sort_indices):
    """
    Calculate the unsort indices from the sort indices.
    :param batch_indices: The original batch indices.
    :param sort_indices: The sort indices.
    :return: The unsort indices.
    """
    unsort_indices = torch.zeros_like(sort_indices)
    for i, idx in enumerate(sort_indices):
        unsort_indices[idx] = i
    return batch_indices[unsort_indices]


class TypeNetUnpadded(nn.Module):

    def __init__(self, num_features, output_dim, between_lstm_dropout=.5, link_LSTMs=True, **kwargs):
        super().__init__()
        self.batch_norm_1 = nn.BatchNorm1d(num_features)
        self.lstm_1 = nn.LSTM(num_features, output_dim, batch_first=True)
        self.batch_norm_2 = nn.BatchNorm1d(output_dim)
        self.dp = nn.Dropout(between_lstm_dropout)
        self.link_LSTMs = link_LSTMs
        self.lstm_2 = nn.LSTM(output_dim, output_dim, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        x = x.clamp(-5, 256)
        x = torch.permute(x, (0, 2, 1))
        x = self.batch_norm_1(x)
        x = torch.permute(x, (0, 2, 1))

        x, (h, c) = self.lstm_1(x)
        link = (h, c) if self.link_LSTMs else None

        x = self.dp(x)

        x = torch.permute(x, (0, 2, 1))
        x = self.batch_norm_2(x)
        x = torch.permute(x, (0, 2, 1))

        x, _ = self.lstm_2(x, link)
        x = x[:, -1, :]  # output on last time-step
        return x


if __name__ == '__main__':
    data = torch.randn((63, 30, 5))
    import random

    tensor_list = []

    for _ in range(64):
        seq_len = random.randint(10, 30)
        t = torch.rand((seq_len, 5))
        if seq_len != 30:
            zeros = torch.zeros(30 - seq_len, 5)
            t = torch.cat([t, zeros], dim=0)
        tensor_list.append(t)
    # t size = [64,30,5]
    tensors = torch.stack(tensor_list, dim=0)
    tensors[1][3][4] = 0
    net = TypeNet(5, 128, seq_len=30, link_LSTMs=True)
    o = net(tensors[0:30])
    loss = nn.TripletMarginLoss()
    out = loss(o, o, o)
    out.backward()

    print(o.shape)
