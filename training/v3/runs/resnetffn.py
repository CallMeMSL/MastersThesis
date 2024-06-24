from pathlib import Path

from ray.tune import choice, uniform
from torch.optim import RAdam

from src.model.lightning_wrapper import ModelVariant
from src.model.zoo.Resnet1d import Bottleneck

DATASET_DIR = Path("~/.data_typenet").expanduser()

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - ResNet with FFN",
    "log_model": "all",
    "description": "Combine CNN with small FFN",
}
preprocessing_args = {
    "dataset_variant": "RemoteUrl",
    "url_source": "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip",
    "download_location": str(DATASET_DIR / "Keystrokes.zip"),
    "extract_location": str(DATASET_DIR),
    "split_variant": "ByUser",
    "train_ratio": 0.8,
    "val_ratio": 0.1,
    "sample_seed": 42,
    "transform_fn": "one_keycode_with_two_key_timings",
    "processed_dataset_path": str(DATASET_DIR / "all.parquet"),
    "train_path": str(DATASET_DIR / "train.parquet"),
    "val_path": str(DATASET_DIR / "val.parquet"),
    "test_path": str(DATASET_DIR / "test.parquet"),
}
dataset_args = {
    "batch_size": choice([128, 256, 512]),
    "seq_len": 30,
    "num_features": 5,
    "num_workers": 2,
    "short_sequence_strategy": "drop",
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "RUST",
    "path": str(DATASET_DIR),
}
model_args = {
    "model_variant": ModelVariant.FFNResNet,
    "output_dim": 128,
    "block": Bottleneck,
    "layers": choice([
        # [2, 2, 2, 2],
        # [3, 4, 6, 3]
        [5, 5]
    ]),
    "connection_dim": choice([1000, 1500, 2000]),
    "ffn_hid_dim": choice([1000, 1500, 2000]),
    "ffn_dropout": choice([.1, .2, .3])
}
train_args = {
    "custom_optimizer": RAdam,
    "tune_runs": 10,
    "parallel_runs": 3,
    "lr": uniform(0.0001, 0.005),
    "min_epochs": 10,
    "max_epochs": 700,
    "max_time": {"hours": 20},
    "early_stopping_patience": 50,
    "precision": "bf16",
    "matmul_precision": "medium",
}
