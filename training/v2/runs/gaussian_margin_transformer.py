from ray.tune import choice
from src.model.lightning_wrapper import ModelVariant

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - GaussianTransformer variable Margin",
    "log_model": "all",
    "description": "Use GaussianRangeEmbeddings and change Margin",
}
dataset_args = {
    "batch_size": choice([256, 512, 1024]),
    "seq_len": 30,
    "num_features": 5,
    "num_workers": 6,
    "dataset_variant": "RUST",
    "dataloader_variant": "RUST"
}
model_args = {
    "model_variant": ModelVariant.GaussianTransformer,
    "output_dim": 128,
    "num_heads": choice([1, 5]),
    "dropout": choice([0.1, 0.3, 0.5]),
    "num_layers": choice([3, 5, 7, 9]),
    "d_hid": choice([4096, 8192]),
    "K": choice([15, 20, 25]),
    "margin": choice([0.01, 0.1, 0.5, 2.0])
}
train_args = {
    "tune_runs": 20,
    "lr": choice([0.001, 0.01, 0.05, 0.1]),
    "min_epochs": 5,
    "max_epochs": 500,
    "early_stopping_patience": 20,
    "precision": "bf16",
    "matmul_precision": "medium"
}
