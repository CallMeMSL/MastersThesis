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
        dim_fit_layers = []
        block_remains = []
        norms = []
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
            dim_fit_layers.append(dim_fit_layer)
            block_remains.append(block_remain)
            norms.append(nn.LayerNorm(current_dim_size))
        self.dim_fit_layers = nn.ModuleList(dim_fit_layers)
        self.block_remains = nn.ModuleList(block_remains)
        self.norms = nn.ModuleList(norms)
        self.final_layer = nn.Linear(current_dim_size, output_dim)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.input_layer(x)
        x = F.relu(x)
        for (_, dim_fit_layer), (_, block_remain), (_, norm) in zip(enumerate(self.dim_fit_layers),
                                                                    enumerate(self.block_remains),
                                                                    enumerate(self.norms)):
            x = dim_fit_layer(x)
            skip = x
            x = block_remain(x)
            x += skip
            x = norm(x)
            x = F.relu(x)
        x = F.dropout(x, self.dp)
        x = self.final_layer(x)
        return x


class StaticMLPBlock(nn.Module):

    def __init__(self, dim, block_size, dropout, activation):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(block_size)])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.activation = activation

    def forward(self, x):
        skip = x
        for layer in self.layers:  # add dropout after each layer or each block??
            x = layer(x)
            x = self.activation(x)
        x = self.dropout(x)
        x += skip
        x = self.norm(x)
        x = self.activation(x)
        return x


class StaticMLPBlockRecSkip(nn.Module):

    def __init__(self, dim, block_size, dropout, activation):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(block_size)])
        self.dropout = nn.Dropout(dropout)
        self.norm_1 = nn.LayerNorm(dim)
        self.norm_2 = nn.LayerNorm(dim)
        self.activation = activation

    def forward(self, x):
        skip = x
        for layer in self.layers:  # add dropout after each layer or each block??
            x = layer(x)
            x = self.activation(x)
        x = self.dropout(x)
        x += skip
        x = self.norm_1(x)
        x += skip
        x = self.norm_2(x)
        x = self.activation(x)
        return x


class StaticDimMLP(nn.Module):

    def __init__(self, seq_len, num_features, output_dim, initial_dimension_growth=2,
                 block_sizes=[7, 5, 3], dropout=.1, block_type=StaticMLPBlock,
                 block_activation=F.relu, **kwargs):
        super().__init__()
        input_size = int(seq_len * num_features)
        dim_size = int(input_size * initial_dimension_growth)
        self.input_layer = nn.Linear(input_size, dim_size)
        self.dp = dropout
        self.blocks = nn.ModuleList(
            [block_type(dim_size, block_size, dropout, block_activation)
             for block_size in block_sizes]
        )
        self.final_layer = nn.Linear(dim_size, output_dim)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.input_layer(x)
        x = F.relu(x)
        for block in self.blocks:
            x = block(x)
        x = F.dropout(x, self.dp)
        x = self.final_layer(x)
        return x


class FixedStaticDimMLP(nn.Module):

    def __init__(self, seq_len, num_features, output_dim, dim_size=960,
                 block_sizes=[7, 5, 3], dropout=.1, block_type=StaticMLPBlock,
                 block_activation=F.relu, **kwargs):
        super().__init__()
        input_size = int(seq_len * num_features)
        self.input_layer = nn.Linear(input_size, dim_size)
        self.dp = dropout
        self.activation = block_activation
        self.blocks = nn.ModuleList(
            [block_type(dim_size, block_size, dropout, block_activation)
             for block_size in block_sizes]
        )
        self.final_layer = nn.Linear(dim_size, output_dim)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.input_layer(x)
        x = self.activation(x)
        for block in self.blocks:
            x = block(x)
        x = F.dropout(x, self.dp)
        x = self.final_layer(x)
        return x


if __name__ == '__main__':
    seq_l = 30
    d = 5
    rand_x = torch.rand((64, seq_l, d)).cuda()
    model = StaticDimMLP(seq_l, d, 128).cuda()
    out = model(rand_x)
    print(out)
    print(out.shape)
