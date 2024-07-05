from pathlib import Path

from ray.tune import choice, quniform
from torch.optim import AdamW, Adam

from src.callbacks import LogGradientFlowCallback
from src.model.lightning_wrapper import ModelVariant

DATASET_DIR = Path("~/.data_typenet").expanduser()

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - MLP static dim",
    "log_model": "all",
    "description": "MLP static dim with different block sizes and initial dimension growth.",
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
    "batch_size": choice([256, 512, 1024]),
    "seq_len": 30,
    "num_features": 5,
    "num_workers": 2,
    "seed": preprocessing_args["sample_seed"],
    "short_sequence_strategy": "drop",
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "RUST",
    "path": str(DATASET_DIR),
}
model_args = {
    "model_variant": ModelVariant.StaticDimMLP,
    "output_dim": 128,
    "initial_dimension_growth": quniform(2.0, 5.0, 1.0),
    "block_sizes": choice([
        [7, 5, 3],
        [12, 3],
        [5, 5, 5, 5, 5],
        [20]
    ]),
}
train_args = {
    "custom_optimizer": Adam,
    "tune_runs": 10,
    "parallel_runs": 2,
    "lr": 0.0001,
    "min_epochs": 20,
    "max_epochs": 700,
    "max_time": {"hours": 20},
    "early_stopping_patience": 50,
    "precision": "bf16",
    "matmul_precision": "medium",
    "additional_callbacks": [LogGradientFlowCallback],
}
