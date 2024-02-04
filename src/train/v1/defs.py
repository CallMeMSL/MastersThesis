import tomllib
from typing import Self
from pathlib import Path

ConfigValue = str | int | bool


class Config:
    train_name: str
    train_description: str
    dataset_args: dict[str, ConfigValue]
    model_args: dict[str, ConfigValue]
    train_args: dict[str, ConfigValue]

    def __init__(self, train_name: str, train_description: str, model_args: dict[str, ConfigValue],
                 dataset_args: dict[str, ConfigValue], train_args: dict[str, ConfigValue]):
        self.train_name = train_name
        self.train_description = train_description
        self.dataset_args = dataset_args
        self.model_args = model_args
        self.train_args = train_args

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        if isinstance(path, str):
            path = Path(path)
        train_name = path.stem.removesuffix(".toml")
        with open(path, 'rb') as f:
            config = tomllib.load(f)
        return cls(train_name, config['train_description'], config['model_args'], config['dataset_args'],
                   config['train_args'])

    @property
    def config_dict(self) -> dict[str, str | int]:
        config = self.model_args | self.dataset_args | self.train_args  # first definition gets taken
        config['train_name'] = self.train_name
        config['train_description'] = self.train_description
        return config


if __name__ == '__main__':
    conf = Config.from_toml("test_train.toml")
    print(conf.__dict__)
