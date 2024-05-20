from pathlib import Path

from ray.tune import choice

from src.model.lightning_wrapper import ModelVariant

DATASET_DIR = Path("~/.data_typenet").expanduser()

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - Bravo Model",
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
    "model_variant": ModelVariant.DualAttentionTransformer,
    "num_layers": choice([1, 2, 3]),
    "k": choice([20, 25, 30]),
    "temporal_heads": choice([1, 5]),
    "channel_heads": choice([1, dataset_args["seq_len"]]),
    "output_dim": 128,
    "ffn_dropout": choice([0.1, 0.3]),
    "transformer_dropout": choice([0.1, 0.3]),
    "d_hid_ffn": choice([264, 1024, 4096]),
}
train_args = {
    "tune_runs": 5,
    "parallel_runs": 5,
    "lr": 0.0001,
    "min_epochs": 20,
    "max_epochs": 700,
    "early_stopping_patience": 50,
    "precision": "bf16",
    "matmul_precision": "medium",
}
