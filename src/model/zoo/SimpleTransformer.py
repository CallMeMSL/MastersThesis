import math

import torch.nn as nn
from torch.nn import TransformerEncoderLayer, TransformerEncoder
from positional_encodings.torch_encodings import PositionalEncoding1D


class SimpleTransformer(nn.Module):

    def __init__(self, seq_len, num_features, output_dim, num_heads, dropout, num_layers, d_hid: int = 2048, **kwargs):
        """
        Simple Transformer model for keystroke embedding generation.

        :param seq_len: Input sequence length
        :param num_features: Embedding dimension, is d_model
        :param output_dim: Output dimension of the generated embedding
        :param num_heads: Number of heads for the multi-head attention
        :param dropout: for training
        :param d_hid: hidden layer dimension in TransformerEncoderLayer
        :param kwargs: left for lightning wrapper
        """
        super().__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.pos_encoder = PositionalEncoding1D(num_features)
        encoder_layer = TransformerEncoderLayer(num_features, num_heads, d_hid, activation="gelu", dropout=dropout,
                                                batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.linear = nn.Linear(num_features, output_dim)

    def forward(self, x):
        """
        :param x: Tensor of shape ``[batch_size, seq_len, embedding_dim]``
        :return: Tensor of shape ``[batch_size, seq_len, output_dim]``
        """
        x = x * math.sqrt(self.num_features)  # scaling for better gradient
        x = x + self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.linear(x)
        return x


class SoftmaxTransformer(nn.Module):

    def __init__(self, *args, **kwargs):
        """
        Simple Transformer model for keystroke embedding generation with a softmax layer at the end.
        :param args: See @SimpleTransformer
        :param kwargs: used to catch the rest of the arguments
        """
        super().__init__()
        self.encoder = SimpleTransformer(*args, **kwargs)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        :param x: Tensor of shape ``[batch_size, seq_len, embedding_dim]``
        :return: Tensor of shape ``[batch_size, seq_len, output_dim]``
        """
        x = self.encoder(x)
        x = self.softmax(x)
        return x


if __name__ == '__main__':
    import torch

    model = SimpleTransformer(30, 5, 128, 5, 0.1, 10)
    print(model)
    print(model(torch.rand(64, 30, 5)).shape)
