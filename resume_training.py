import shutil
import sys
from multiprocessing import cpu_count
from pathlib import Path

import mlflow
import ray
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger
from ray.util.multiprocessing import Pool
from tl_py import run_preprocessing_pipeline

from src.data.Aalto import AaltoDataModule
from src.model.lightning_wrapper import KeystrokeRecognitionLightningModel


def manage_dataset_preprocessing(config: dict):
    if config["dataset_variant"] == "RemoteUrl":
        paths_to_check = [config["train_path"], config["val_path"], config["test_path"]]
        all_exist = all([Path(p).exists() for p in paths_to_check])
        if not all_exist:
            shutil.rmtree(config["extract_location"], ignore_errors=True)
        else:
            print("dataset found at location, ignoring preprocessing")
            return
    run_preprocessing_pipeline(**config)


def start_train(run_name_with_path: dict, experiment_name: str):
    ckpt_path = str(run_name_with_path[1].expanduser())
    run_name = run_name_with_path[0]
    model = KeystrokeRecognitionLightningModel.load_from_checkpoint(ckpt_path)
    config = model.hparams
    if "matmul_precision" in config:
        torch.set_float32_matmul_precision(config["matmul_precision"])
    dataset = AaltoDataModule(**config)
    mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
    client = mlflow.tracking.MlflowClient("https://mlflow.infra.deepsign.de")
    run_id = get_run_id(client, experiment_name, run_name)
    mlflow.start_run(run_id) # update run status to running
    logger = MLFlowLogger(experiment_name=experiment_name,
                          tracking_uri="https://mlflow.infra.deepsign.de",
                          run_name=run_name,
                          run_id=run_id,
                          log_model=config["log_model"])

    early_stopping = EarlyStopping(monitor="val_loss", patience=config["early_stopping_patience"], check_finite=True,
                                   mode="min")
    train_loss_health = EarlyStopping(monitor="train_loss", patience=1000, check_finite=True, mode="min")
    save_models = ModelCheckpoint(monitor="val_eer", save_last=True, save_top_k=4, mode="min")
    callbacks = [early_stopping, save_models, train_loss_health]

    trainer = Trainer(precision=config["precision"], accelerator="gpu", logger=logger, callbacks=callbacks,
                      min_epochs=config["min_epochs"], max_epochs=config["max_epochs"], auto_lr_find=False)
    trainer.fit(model, dataset, ckpt_path=str(ckpt_path))


def download_last_checkpoint(experiment_name: str, run_name: str, tracking_uri: str) -> Path:
    client = mlflow.tracking.MlflowClient()
    run_id = get_run_id(client, experiment_name, run_name)
    artifacts_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="model/checkpoints/last",
        tracking_uri=tracking_uri
    )
    return Path(artifacts_path) / "last.ckpt"


def get_run_id(client, experiment_name, run_name):
    experiment_id = client.get_experiment_by_name(experiment_name).experiment_id
    runs = client.search_runs([experiment_id])
    fitting_runs = [run for run in runs if run.info.run_name == run_name]
    num_fitting_runs = len(fitting_runs)
    if num_fitting_runs != 1:
        print(f"Found {num_fitting_runs} fitting runs for run {run_name} in experiment {experiment_name}.")
        sys.exit(1)
    run_id = fitting_runs[0].info.run_id
    return run_id


def train_in_parallel(experiment, run_names_with_paths: list[tuple[str, Path]]):
    parallel_runs = len(run_names_with_paths)
    with Pool(parallel_runs,
              ray_remote_args={
                  "num_cpus": cpu_count() / parallel_runs,
                  "num_gpus": 1 / parallel_runs
              }) as pool:
        pool.map(lambda x: start_train(x, experiment), run_names_with_paths, chunksize=1)


if __name__ == '__main__':
    tui = "https://mlflow.infra.deepsign.de"
    if len(sys.argv) <= 2:
        print('Usage: python resume_training.py <experiment_name> <mlflow run name 1> ...')
        sys.exit(1)

    mlflow.set_tracking_uri(tui)
    e_name = sys.argv[1]
    run_names = sys.argv[2:]

    ray.init(num_cpus=cpu_count(), num_gpus=1)
    paths = [download_last_checkpoint(e_name, run_name, tui) for run_name in run_names]
    train_in_parallel(e_name, list(zip(run_names, paths)))
