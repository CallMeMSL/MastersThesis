from torch import nn
from torch.nn import functional as F

EmbeddingInfo = tuple[int, int]
"""
    Tuple of (num_embeddings, embedding_dim)
"""


class FullEmbedding(nn.Module):

    def __init__(self, embedding_layers: list[EmbeddingInfo], **kwargs):
        super().__init__(**kwargs)
        self.embedding_info = embedding_layers

        self.embedding_layers = nn.ModuleList([
            nn.Embedding(num_embeddings, embedding_dim)
            for num_embeddings, embedding_dim in self.embedding_info
        ])

    def forward(self, x):
        for i, embedding_layer in enumerate(self.embedding_layers):
            x = embedding_layer(x[:, :, i].long())
        return x
