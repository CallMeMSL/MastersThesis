import torch
from torch import nn, Tensor
from torch.nn import functional as F
from src.model.zoo.Bins import hl_bins, il_bins, pl_bins, rl_bins


class AaltoEmbedding(nn.Module):
    def __init__(self, key_dim=8, hl_dim=8, il_dim=8, pl_dim=8, rl_dim=8,
                 hl_bin=hl_bins, il_bin=il_bins, pl_bin=pl_bins, rl_bin=rl_bins, **kwargs):
        super().__init__()
        self.register_buffer("hl_bin", hl_bin.unsqueeze(0).unsqueeze(0))
        self.register_buffer("il_bin", il_bin.unsqueeze(0).unsqueeze(0))
        self.register_buffer("pl_bin", pl_bin.unsqueeze(0).unsqueeze(0))
        self.register_buffer("rl_bin", rl_bin.unsqueeze(0).unsqueeze(0))
        self.key_embedding = nn.Embedding(258, key_dim)
        self.hl_embedding = nn.Embedding(hl_bin.shape[0], hl_dim)
        self.il_embedding = nn.Embedding(il_bin.shape[0], il_dim)
        self.pl_embedding = nn.Embedding(pl_bin.shape[0], pl_dim)
        self.rl_embedding = nn.Embedding(rl_bin.shape[0], rl_dim)

        self.output_dim = key_dim + hl_dim + il_dim + pl_dim + rl_dim

    @staticmethod
    def get_index_from_bin(x, bin_buffer) -> Tensor:
        """
        returns the index for the bin_embedding using the bin_buffer as reference

        x shape: (batch_size, seq_len, 1)
        bin_buffer: one from the buffers
        """
        return (x.unsqueeze(2) - bin_buffer).cumsum(2).argmax(2)

    def forward(self, x):
        key = (x[:, :, 0] * 256).long().clamp(0, 257)
        hl_index = self.get_index_from_bin(x[:, :, 1], self.hl_bin)
        il_index = self.get_index_from_bin(x[:, :, 2], self.il_bin)
        pl_index = self.get_index_from_bin(x[:, :, 3], self.pl_bin)
        rl_index = self.get_index_from_bin(x[:, :, 4], self.rl_bin)
        x = torch.cat([
            self.key_embedding(key),
            self.hl_embedding(hl_index),
            self.il_embedding(il_index),
            self.pl_embedding(pl_index),
            self.rl_embedding(rl_index),
        ], dim=-1)
        return x


if __name__ == '__main__':
    sample = torch.rand((2, 30, 5))
    model = AaltoEmbedding()
    out = model(sample)
    print(out)
    print(out.shape)
