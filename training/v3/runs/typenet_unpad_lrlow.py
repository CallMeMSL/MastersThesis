from pathlib import Path

from ray.tune import choice
from torch.optim import Adam, AdamW

from src.callbacks import LogGradientFlowCallback
from src.model.lightning_wrapper import ModelVariant

DATASET_DIR = Path("~/.data_typenet_small_padding_30_min").expanduser()

mlflow_args = {
    "tracking_uri": "http://35.209.213.100/",
    "experiment_name": "MT - Typenet revised unpadded low lr big batch",
    "log_model": "all",
    "description": "retry typenet",
}
preprocessing_args = {
    "dataset_variant": "RemoteUrl",
    "url_source": "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip",
    "download_location": str(DATASET_DIR / "Keystrokes.zip"),
    "extract_location": str(DATASET_DIR),
    "split_variant": "TypeNet",
    "train_min_seq_len": 30,
    "train_users": 68_000,
    "num_fitting_inputs_for_train": 10,
    "val_enrollment_samples": 10,
    "sample_seed": 42,
    "transform_fn": "one_keycode_with_two_key_timings",
    "processed_dataset_path": str(DATASET_DIR / "all.parquet"),
    "train_path": str(DATASET_DIR / "train.parquet"),
    "val_path": str(DATASET_DIR / "val.parquet"),
    "test_path": str(DATASET_DIR / "test.parquet"),
}
dataset_args = {
    "batch_size": 512,
    "seq_len": 30,
    "num_features": 5,
    "num_workers": 2,
    "short_sequence_strategy": "pad_zero",
    "dataset_implementation_variant": "RUST",
    "dataloader_implementation_variant": "SHARED-RUST",
    "path": str(DATASET_DIR)
}
model_args = {
    "margin": 1,
    "model_variant": ModelVariant.TypeNetLSTM,
    "between_lstm_dropout": choice([.3, 0.5]),
    "swap_loss": True,
    "link_LSTMs": False,
    "output_dim": 128,
}
train_args = {
    "custom_optimizer": Adam,
    "tune_runs": 4,
    "lr": 0.0001,
    "parallel_runs": 1,
    "min_epochs": 20,
    "max_epochs": 700,
    "early_stopping_patience": 20,
    "precision": 32,
    "matmul_precision": "medium",
    "additional_callbacks": [LogGradientFlowCallback],
}
