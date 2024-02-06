import math

from torch import nn
from torch.nn import TransformerEncoderLayer, TransformerEncoder

from src.model.positional_encoding.Gaussian import GaussianPositionalEncoding


class GaussianTransformer(nn.Module):

    def __init__(self, seq_len, num_features, output_dim, num_heads, dropout, num_layers, K, d_hid: int = 2048,
                 **kwargs):
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.pos_encoder = GaussianPositionalEncoding(K, num_features, seq_len)
        encoder_layer = TransformerEncoderLayer(num_features, num_heads, d_hid, activation="gelu", dropout=dropout,
                                                batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.linear = nn.Linear(num_features, output_dim)

    def forward(self, x):
        x = x * math.sqrt(self.num_features)  # scaling for better gradient
        x = x + self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.linear(x)
        return x


if __name__ == '__main__':
    import torch

    model = GaussianTransformer(30, 5, 128, 5, 0.1, 3, 5)
    r = torch.rand(3, 30, 5)
    print(model(r).shape)
