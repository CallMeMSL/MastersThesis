from pathlib import Path

from ray.tune import choice

from src.model.lightning_wrapper import ModelVariant

DATASET_DIR = Path('~/.data_typenet_enroll').expanduser()

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - TypeNet Enrollment",
    "log_model": "all",
    "description": "Enrollment split with bigger dataset",
}
preprocessing_args = {
    "dataset_variant": "RemoteUrl",
    "url_source": "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip",
    "download_location": str(DATASET_DIR / "Keystrokes.zip"),
    "extract_location": str(DATASET_DIR),

    "split_variant": "ByEnrollmentSession",
    "train_ratio": 0.66,
    "val_ratio": 0.14,
    "sample_seed": 42,

    "transform_fn": "one_keycode_with_two_key_timings",
    "processed_dataset_path": str(DATASET_DIR / "all.parquet"),
    "train_path": str(DATASET_DIR / "train.parquet"),
    "val_path": str(DATASET_DIR / "val.parquet"),
    "test_path": str(DATASET_DIR / "test.parquet"),
}
dataset_args = {
    "batch_size": choice([32, 64, 128]),
    "seq_len": 30,
    "num_features": 5,
    "num_workers": 6,
    "short_sequence_strategy": "pad_zero",
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "RUST",
    "path": str(DATASET_DIR)
}
model_args = {
    "model_variant": ModelVariant.TypeNetLSTM,
    "between_lstm_dropout": choice([0.1, .3, 0.5]),
    "link_LSTMs": choice([True, False]),
    "output_dim": 128,
}
train_args = {
    "tune_runs": 5,
    "parallel_runs": 1,
    "lr": 0.0001,
    "min_epochs": 20,
    "max_epochs": 700,
    "early_stopping_patience": 30,
    "precision": 32,
    "matmul_precision": "medium",
}
