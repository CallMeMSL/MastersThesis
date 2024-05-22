import math

import torch
from positional_encodings.torch_encodings import PositionalEncoding1D
from torch import nn

from src.model.positional_encoding.Gaussian import GaussianPositionalEncoding


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, channel_heads, temporal_heads, dropout, seq_len):
        super(TransformerEncoderLayer, self).__init__()

        self.temporal_attention = nn.MultiheadAttention(d_model, channel_heads, batch_first=True)
        self.channel_attention = nn.MultiheadAttention(seq_len, temporal_heads, batch_first=True)

        self.attn_norm = nn.LayerNorm(d_model)

        self.cnn_units = seq_len

        self.cnn = nn.Sequential(
            nn.Conv2d(1, self.cnn_units, (1, 1), stride=1),
            nn.BatchNorm2d(self.cnn_units),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Conv2d(self.cnn_units, self.cnn_units, (3, 3), padding=1),
            nn.BatchNorm2d(self.cnn_units),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Conv2d(self.cnn_units, 1, (5, 5), padding=2),
            nn.BatchNorm2d(1),
            nn.Dropout(dropout),
            nn.ReLU()
        )

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x_temporal = self.temporal_attention(x, x, x)[0]

        x_t = x.transpose(-1, -2)
        x_channel = self.channel_attention(x_t, x_t, x_t)[0].transpose(-1, -2)

        x = self.attn_norm(x + x_temporal + x_channel)
        x = self.final_norm(x + self.cnn(x.unsqueeze(dim=1)).squeeze(dim=1))

        return x


class TransformerDualAttentionEncoder(nn.Module):
    def __init__(self, d_model, temporal_heads, channel_heads, seq_len, num_layers=2, dropout=0.1):
        super(TransformerDualAttentionEncoder, self).__init__()

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(TransformerEncoderLayer(d_model, temporal_heads, channel_heads, dropout, seq_len))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class DualAttentionTransformer(nn.Module):

    def __init__(self, num_layers, num_features, k, temporal_heads, channel_heads, seq_len, output_dim,
                 d_hid_ffn=250, ffn_dropout=.1, inner_dropout=.1, **kwargs):
        super(DualAttentionTransformer, self).__init__()

        self.pos_encoding = GaussianPositionalEncoding(k, num_features, seq_len)

        self.encoder = TransformerDualAttentionEncoder(num_features, temporal_heads, channel_heads, seq_len, num_layers,
                                                       inner_dropout)

        self.ffn = nn.Sequential(
            nn.Linear(seq_len * num_features, d_hid_ffn),
            nn.ReLU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(d_hid_ffn, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.pos_encoding(x)
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        x = self.ffn(x)
        return x


class DualAttentionTransformerVanillaEncoding(nn.Module):

    def __init__(self, num_layers, num_features, temporal_heads, channel_heads, seq_len, output_dim,
                 d_hid_ffn=250, ffn_dropout=.1, inner_dropout=.1, **kwargs):
        super(DualAttentionTransformerVanillaEncoding, self).__init__()

        self.scaling_factor = math.sqrt(num_features)
        self.pos_encoding = PositionalEncoding1D(num_features)

        self.encoder = TransformerDualAttentionEncoder(num_features, temporal_heads, channel_heads, seq_len, num_layers,
                                                       inner_dropout)

        self.ffn = nn.Sequential(
            nn.Linear(seq_len * num_features, d_hid_ffn),
            nn.ReLU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(d_hid_ffn, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = x * self.scaling_factor
        x = self.pos_encoding(x)
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        x = self.ffn(x)
        return x


if __name__ == '__main__':
    model = DualAttentionTransformerVanillaEncoding(2, 5,  5, 5, 30, 128).cuda()
    r = torch.rand(3, 30, 5).cuda()
    print(model(r).shape)
