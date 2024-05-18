import shutil
import sys
from multiprocessing import cpu_count
from pathlib import Path

import mlflow
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from ray import tune, train
from ray.tune.integration.pytorch_lightning import TuneReportCheckpointCallback
from tl_py import run_preprocessing_pipeline
from pytorch_lightning.loggers import MLFlowLogger
from wonderwords import RandomWord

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
    run_name_with_path: tuple[str, Path] = run_name_with_path["run_name_with_path"]
    ckpt_path = str(run_name_with_path[1].expanduser())
    model = KeystrokeRecognitionLightningModel.load_from_checkpoint(ckpt_path)
    config = model.hparams
    if "matmul_precision" in config:
        torch.set_float32_matmul_precision(config["matmul_precision"])
    dataset = AaltoDataModule(**config)
    mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
    logger = MLFlowLogger(experiment_name=experiment_name,
                          tracking_uri="https://mlflow.infra.deepsign.de",
                          run_name=run_name_with_path[0],
                          log_model=config["log_model"])

    early_stopping = EarlyStopping(monitor="val_loss", patience=config["early_stopping_patience"], check_finite=True,
                                   mode="min")
    train_loss_health = EarlyStopping(monitor="train_loss", patience=1000, check_finite=True, mode="min")
    save_models = ModelCheckpoint(monitor="val_eer", save_last=True, save_top_k=4, mode="min")
    metrics = {"loss": "val_loss", "eer": "val_eer"}
    callbacks = [early_stopping, save_models, train_loss_health,
                 TuneReportCheckpointCallback(metrics, on="validation_end")]

    trainer = Trainer(precision=config["precision"], accelerator="gpu", logger=logger, callbacks=callbacks,
                      min_epochs=config["min_epochs"], max_epochs=config["max_epochs"], auto_lr_find=False)
    trainer.fit(model, dataset, ckpt_path=str(ckpt_path))


def download_last_checkpoint(experiment_name: str, run_name: str, tracking_uri: str) -> Path:
    client = mlflow.tracking.MlflowClient()
    experiment_id = client.get_experiment_by_name(experiment_name).experiment_id
    runs = client.search_runs([experiment_id])
    fitting_runs = [run for run in runs if run.info.run_name == run_name]
    num_fitting_runs = len(fitting_runs)
    if num_fitting_runs != 1:
        print(f"Found {num_fitting_runs} fitting runs for run {run_name} in experiment {experiment_name}.")
        sys.exit(1)
    run_id = runs[0].info.run_id
    artifacts_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="model/checkpoints/last",
        tracking_uri=tracking_uri
    )
    return Path(artifacts_path) / "last.ckpt"


def tune_model(experiment, run_names_with_paths: list[tuple[str, Path]]):
    parallel_runs = len(paths)
    trainable = tune.with_parameters(start_train, experiment_name=experiment)
    tuner = tune.Tuner(
        tune.with_resources(trainable, resources={"cpu": cpu_count() / parallel_runs, "gpu": 1 / parallel_runs}),
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            num_samples=parallel_runs,
            trial_dirname_creator=lambda x: "".join(RandomWord().random_words(4))
        ),
        run_config=train.RunConfig(),
        param_space={"run_names_with_path": tune.choice(run_names_with_paths)},
    )
    results = tuner.fit()
    res_conf = results.get_best_result().config
    mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
    experiment = mlflow.set_experiment(experiment)
    experiment.tags["mlflow.note.content"] = str(res_conf)


if __name__ == '__main__':
    tui = "https://mlflow.infra.deepsign.de"
    if len(sys.argv) <= 2:
        print('Usage: python resume_training.py <experiment_name> <mlflow run name 1> ...')
        sys.exit(1)

    mlflow.set_tracking_uri(tui)
    e_name = sys.argv[1]
    run_names = sys.argv[2:]

    paths = [download_last_checkpoint(e_name, run_name, tui) for run_name in run_names]
    tune_model(e_name, zip(run_names, paths))
