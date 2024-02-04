import sys

from training.v1.defs import Config
from training.v1.main import start_train

if __name__ == '__main__':
    conf = Config.from_toml(sys.argv[1])
    start_train(conf)
