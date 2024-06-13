import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):

    def __init__(self, seq_len, num_features, output_dim, initial_dimension_growth=2, block_dimension_growth=.8,
                 block_sizes=[7, 5, 3], dropout=.1, **kwargs):
        super().__init__()
        input_size = int(seq_len * num_features)
        current_dim_size = int(input_size * initial_dimension_growth)
        self.input_layer = nn.Linear(input_size, current_dim_size)
        self.blocks = []
        self.norms = []
        self.dp = dropout
        for block_size in block_sizes:
            new_dim = int(current_dim_size * block_dimension_growth)
            dim_fit_layer = nn.Linear(current_dim_size, new_dim)
            current_dim_size = new_dim
            block_remain = nn.Sequential(*[nn.Sequential(
                nn.Linear(current_dim_size, current_dim_size),
                nn.ReLU())
                for _ in range(block_size - 1)],
                                         nn.Dropout(self.dp))
            self.blocks.append((dim_fit_layer, block_remain))
            self.norms.append(nn.LayerNorm(current_dim_size))
        self.final_layer = nn.Linear(current_dim_size, output_dim)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.input_layer(x)
        x = F.relu(x)
        for (dim_fit_layer, block_remain), norm in zip(self.blocks, self.norms):
            x = dim_fit_layer(x)
            skip = x
            x = block_remain(x)
            x += skip
            x = norm(x)
            x = F.relu(x)
        x = F.dropout(x, self.dp)
        x = self.final_layer(x)
        return x


if __name__ == '__main__':
    seq_l = 30
    d = 5
    rand_x = torch.rand((64, seq_l, d))
    model = MLP(seq_l, d, 128)
    out = model(rand_x)
    print(out)
    print(out.shape)
