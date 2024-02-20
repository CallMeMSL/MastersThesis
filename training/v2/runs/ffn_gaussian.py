from ray.tune import choice, uniform
from src.model.lightning_wrapper import ModelVariant

mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - Gaussian Encoder with FFN",
    "log_model": "all",
    "description": "Transformer with ffn afterwards and gaussian",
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
    "model_variant": ModelVariant.GaussianFFNTransformer,
    "output_dim": 128,
    "num_heads": choice([1, 5]),
    "dropout": choice([0.1, 0.3, 0.5]),
    "num_layers": choice([3, 5, 7, 9]),
    "d_hid_transformer": choice([2048, 4096]),
    "d_hid_ffn": choice([1024, 2048, 4096, 6144]),
    "K": choice([15, 20, 25]),
}
train_args = {
    "tune_runs": 20,
    "lr": uniform(1e-5, 1e-3),
    "min_epochs": 5,
    "max_epochs": 500,
    "early_stopping_patience": 10,
    "precision": "bf16",
    "matmul_precision": "medium"
}
