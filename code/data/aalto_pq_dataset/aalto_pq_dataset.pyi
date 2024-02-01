import os
from typing import Iterator

import torch


class AaltoRustDataset:

    def __new__(cls, path: str | os.PathLike, sequence_len: int, num_features: int, is_fit: bool,
                use_random_slice: bool, **kwargs) -> AaltoRustDataset:
        ...

    def __len__(self) -> int:
        ...

    def __getitem__(self, index: int) -> (torch.Tensor, torch.Tensor, torch.Tensor) | torch.Tensor:
        ...

    @property
    def use_random_slice(self) -> bool:
        ...

    @property
    def sequence_len(self) -> int:
        ...

    @property
    def num_features(self) -> int:
        ...


class AaltoRustDataLoader:

    def __new__(cls, dataset: AaltoRustDataset, batch_size: int, num_workers: int, shuffle: bool,
                prefetch_factor: int, **kwargs) -> AaltoRustDataLoader:
        ...

    def __len__(self) -> int:
        ...

    def __iter__(self) -> Iterator[torch.Tensor]:
        ...

    def __next__(self) -> torch.Tensor:
        ...

    @property
    def batch_size(self) -> int:
        ...

    @property
    def num_workers(self) -> int:
        ...

    @property
    def prefetch_factor(self) -> bool:
        ...
