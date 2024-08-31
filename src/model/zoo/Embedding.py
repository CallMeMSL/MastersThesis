import torch
from torch import nn
from torch.nn import functional as F




class AaltoEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.register_buffer("hf_bucket", torch.tensor())

    def forward(self, x):
        return self.embedding(x)
