from pathlib import Path

from ray import tune
from ray.tune import choice, quniform
from torch.nn.functional import gelu
from torch.optim import AdamW, Adam

from src.callbacks import LogGradientFlowCallback
from src.model.lightning_wrapper import ModelVariant
from src.model.zoo.Perceptron import StaticMLPBlockRecSkip

DATASET_DIR = Path("~/.data_typenet").expanduser()

mlflow_args = {
    "tracking_uri": "http://35.209.213.100/",
    "experiment_name": "MT - Swapping with MLP",
    "log_model": "all",
    "description": "Typeformer data, static dim mlp and key embeddings",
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
    "batch_size": 1024,
    "seq_len": 30,
    "num_features": 10,
    "num_workers": 2,
    "seed": preprocessing_args["sample_seed"],
    "short_sequence_strategy": "drop",
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "RUST",
    "path": str(DATASET_DIR),
}
model_args = {
    "model_variant": ModelVariant.FixedStaticDimMLP,
    "output_dim": 128,
    "dim_size": 900,
    "block_sizes": [5, 5, 5, 5, 5],
    "block_type": StaticMLPBlockRecSkip,
    "block_activation": gelu,
    "key_embedding_dim": 8,
}
train_args = {
    "custom_optimizer": AdamW,
    "margin": tune.choice([0.5, 1, 1.5, 2]),
    "swap_loss": tune.choice([True, False]),
    "tune_runs": 10,
    "parallel_runs": 3,
    "lr": 0.0001,
    "min_epochs": 20,
    "max_epochs": 700,
    "max_time": {"hours": 20},
    "early_stopping_patience": 50,
    "precision": "bf16",
    "matmul_precision": "medium",
    "additional_callbacks": [LogGradientFlowCallback],
}
