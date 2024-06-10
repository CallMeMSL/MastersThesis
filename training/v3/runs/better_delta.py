from pathlib import Path

from ray.tune import uniform
from torch.optim import RAdam

from src.model.lightning_wrapper import ModelVariant

DATASET_DIR = Path("~/.data_behaveformer").expanduser()

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - Delta Model RAdam",
    "log_model": "all",
    "description": "Triplets, GER, Vanilla Transformer",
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
    "transform_fn": "one_keycode_with_three_key_timings",
    "processed_dataset_path": str(DATASET_DIR / "all.parquet"),
    "train_path": str(DATASET_DIR / "train.parquet"),
    "val_path": str(DATASET_DIR / "val.parquet"),
    "test_path": str(DATASET_DIR / "test.parquet"),
}
dataset_args = {
    "batch_size": 1024,
    "seq_len": 30,
    "num_features": 10,
    "num_workers": 6,
    "short_sequence_strategy": "drop",
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "RUST",
    "path": str(DATASET_DIR),
}
model_args = {
    "model_variant": ModelVariant.GaussianFFNTransformer,
    "output_dim": 128,
    "num_heads": 1,
    "dropout": .1,
    "num_layers": 5,
    "k": 30,
    "d_hid_transformer": 4096,
    "d_hid_ffn": 1024,
}
train_args = {
    "custom_optimizer": RAdam,
    "tune_runs": 5,
    "parallel_runs": 2,
    "lr": uniform(1e-6, 1e-2),
    "min_epochs": 10,
    "max_epochs": 700,
    "early_stopping_patience": 50,
    "precision": "bf16",
    "matmul_precision": "medium",
}
