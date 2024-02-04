import tomllib
from os import PathLike


class Config:
    train_name: str
    model_args: dict[str, str | int]
    dataset_args: dict[str, str | int]
    train_args: dict[str, str | int]

    def __init__(self, train_name: str, train_description: str, model_args: dict[str, str | int],
                 dataset_args: dict[str, str | int], train_args: dict[str, str | int]):
        self.train_name = train_name
        self.train_description = train_description
        self.model_args = model_args
        self.dataset_args = dataset_args
        self.train_args = train_args

    @classmethod
    def from_toml(cls, path: str | PathLike[str]) -> 'Config':
        with open(path, 'rb') as f:
            config = tomllib.load(f)
        return cls(config['train_name'], config['train_description'], config['model_args'], config['dataset_args'],
                   config['train_args'])

    @property
    def config_dict(self) -> dict[str, str | int]:
        return self.model_args | self.dataset_args | self.train_args
