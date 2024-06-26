from pathlib import Path

from ray.tune import choice, quniform
from torch.optim import RAdam

from src.model.lightning_wrapper import ModelVariant

DATASET_DIR = Path("~/.data_typenet").expanduser()

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - MLP initial tries",
    "log_model": "all",
    "description": "Behave Former without Triplets",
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
    "num_workers": 6,
    "short_sequence_strategy": choice(["pad_zero", "drop"]),
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "RUST",
    "path": str(DATASET_DIR),
}
model_args = {
    "model_variant": ModelVariant.MLP,
    "output_dim": 128,
    "initial_dimension_growth": quniform(2.0, 5.0, 1.0),
    "block_dimension_growth": 1,
    "transformer_dropout": choice([0.1, 0.3]),
    "block_sizes": choice([
        [7, 5, 3],
        [12, 3],
        [5, 5, 5, 5, 5],
    ]),
}
train_args = {
    "custom_optimizer": RAdam,
    "tune_runs": 10,
    "parallel_runs": 5,
    "plot_gradient_flow": True,
    "lr": 0.01,
    "min_epochs": 20,
    "max_epochs": 700,
    "max_time": {"hours": 20},
    "early_stopping_patience": 50,
    "precision": "bf16",
    "matmul_precision": "medium",
}
