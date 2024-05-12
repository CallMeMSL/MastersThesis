from positional_encodings.torch_encodings import PositionalEncoding1D
from torch import nn
import math


class FFNTransformer(nn.Module):

    def __init__(self, seq_len, num_features, output_dim, num_heads, dropout, num_layers, d_hid_transformer=2048,
                 d_hid_ffn=2048, **kwargs):
        """
        Simple Transformer model for keystroke embedding generation.

        :param seq_len: Input sequence length
        :param num_features: Embedding dimension, is d_model
        :param output_dim: Output dimension of the generated embedding
        :param num_heads: Number of heads for the multi-head attention
        :param dropout: for training
        :param d_hid_transformer: hidden layer dimension in TransformerEncoderLayer
        :param d_hid_ffn: hidden layer dimension in the feed-forward network
        :param kwargs: left for lightning wrapper
        """
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.scaling_factor = math.sqrt(num_features)
        self.pos_encoder = PositionalEncoding1D(num_features)
        encoder_layer = nn.TransformerEncoderLayer(num_features, num_heads, d_hid_transformer, activation="relu",
                                                   dropout=dropout,
                                                   batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.ffn = nn.Sequential(
            nn.Linear(num_features * seq_len, d_hid_ffn),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid_ffn, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        """
        :param x: Tensor of shape ``[batch_size, seq_len, embedding_dim]``
        :return: Tensor of shape ``[batch_size, output_dim]``
        """
        x = x * self.scaling_factor  # scaling for better gradient
        x = x + self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.flatten(start_dim=1)
        x = self.ffn(x)
        return x


if __name__ == '__main__':
    import torch

    model = FFNTransformer(30, 5, 128, 5, 0.1, 3, 2048, 2048)
    r = torch.rand(3, 30, 5)
    print(r)
    r = model(r)
    print(r)
