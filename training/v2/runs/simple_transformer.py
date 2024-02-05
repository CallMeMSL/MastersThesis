from ray.tune import choice
from src.model.lightning_wrapper import ModelVariant


mlflow_args = {
    "tracking_uri": "https://mlflow.infra.deepsign.de",
    "experiment_name": "MT - SimpleTransformer Initial Tuning",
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
    "model_variant": ModelVariant.SimpleTransformer,
    "output_dim": 128,
    "num_heads": choice([1, 5]),
    "dropout": choice([0.1, 0.3, 0.5]),
    "num_layers": choice([1, 2, 3]),
    "d_hid": choice([512, 1024, 2048, 4096])
}
train_args = {
    "tune_runs": 10,
    "lr": choice([0.001, 0.01, 0.05, 0.1]),
    "min_epochs": 20,
    "max_epochs": 500,
    "early_stopping_patience": 20,
    "precision": "bf16",
    "matmul_precision": "medium"
}
