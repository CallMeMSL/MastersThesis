import sys

from training.v2.defs import Config
from training.v2.main import tune_model

if __name__ == '__main__':
    path = sys.argv[1]
    if "/" in path:
        conf = Config.from_toml(path)
    else:
        conf = Config.from_py(path)
    tune_model(conf)
