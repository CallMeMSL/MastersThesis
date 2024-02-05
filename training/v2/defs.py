import importlib
import tomllib
from typing import Self
from pathlib import Path

from ray.tune import choice
from ray.tune.search.sample import Categorical

ConfigValue = str | int | bool | Categorical
ConfigDict = dict[str, ConfigValue]


class Config:
    mlflow_args: ConfigDict
    dataset_args: ConfigDict
    model_args: ConfigDict
    train_args: ConfigDict

    def __init__(self, mlflow_args: ConfigDict, model_args: ConfigDict,
                 dataset_args: ConfigDict, train_args: ConfigDict):
        self.mlflow_args = mlflow_args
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
        config["mlflow_args"]['train_name'] = train_name
        return cls(config["mlflow_args"], config['model_args'], config['dataset_args'],
                   config['train_args'])

    @classmethod
    def from_py(cls, path: str | Path) -> Self:
        if isinstance(path, Path):
            path = str(path).removesuffix(".py").replace("/", ".")
        train_name = path
        module = importlib.import_module(path)
        mlflow_args = module.mlflow_args
        model_args = module.model_args
        dataset_args = module.dataset_args
        train_args = module.train_args

        mlflow_args['train_name'] = train_name
        return cls(mlflow_args, model_args, dataset_args, train_args)

    @property
    def config_dict(self) -> ConfigDict:
        config = self.mlflow_args | self.model_args | self.dataset_args | self.train_args  # first definition gets taken
        return config
