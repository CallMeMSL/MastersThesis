from ray.tune import choice

from src.data.Aalto import AaltoDatasetVariant, AaltoDataLoaderVariant
from src.model.lightning_wrapper import ModelVariant

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "Masters Thesis",
    "log_model": "all",
    "description": "Test Training with ray tuning",
}
dataset_args = {
    "batch_size": choice([32, 64, 128]),
    "seq_len": 30,
    "num_features": 5,
    "num_workers": 6,
    "dataset_variant": "RUST",
    "dataloader_variant": "RUST"
}
model_args = {
    "model_variant": ModelVariant.TypeNetLSTM,
    "output_dim": 128,
}
train_args = {
    "tune_runs": 2,
    "lr": choice([0.001, 0.01, 0.1]),
    "min_epochs": 1,
    "max_epochs": 2,
    "early_stopping_patience": 20,
    "precision": 32
}
