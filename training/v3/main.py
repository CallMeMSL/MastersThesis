import shutil
import sys
from multiprocessing import cpu_count
from pathlib import Path

import mlflow
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import MLFlowLogger
from ray import tune, train
from ray.tune.integration.pytorch_lightning import TuneReportCheckpointCallback
from tl_py import run_preprocessing_pipeline
from wonderwords import RandomWord

from src.data.Aalto import AaltoDataModule, load_into_ray_shared_memory, SharedRayAaltoDataModule
from src.model.lightning_wrapper import KeystrokeRecognitionLightningModel, SlowKeystrokeRecognitionLightningModel
from training.v3.defs import Config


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


def start_train(config: dict, experiment_name: str, train_ref, val_ref):
    name = "".join([w.capitalize() for w in RandomWord().random_words(4)])
    if "matmul_precision" in config:
        torch.set_float32_matmul_precision(config["matmul_precision"])
    if "seed" in config:
        torch.manual_seed(config["seed"])
    if train_ref is not None and val_ref is not None:
        dataset = SharedRayAaltoDataModule(train_ref, val_ref, **config)
    else:
        dataset = AaltoDataModule(**config)
    if "slow_mode" in config and config["slow_mode"]:
        model = SlowKeystrokeRecognitionLightningModel(**config)
    else:
        model = KeystrokeRecognitionLightningModel(**config)
    tracking_uri = config.get("tracking_uri", "https://mlflow.infra.deepsign.de")
    mlflow.set_tracking_uri(tracking_uri)
    logger = MLFlowLogger(experiment_name=experiment_name,
                          tracking_uri=tracking_uri,
                          run_name=name,
                          log_model=config["log_model"])

    early_stopping = EarlyStopping(monitor="val_loss", patience=config["early_stopping_patience"], check_finite=True,
                                   strict=False, mode="min")
    save_models = ModelCheckpoint(monitor="val_eer", save_last=True, save_top_k=4, mode="min")
    metrics = {"loss": "val_loss", "eer": "val_eer"}
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [early_stopping, save_models, lr_monitor,
                 TuneReportCheckpointCallback(metrics, on="validation_end")]

    if "additional_callbacks" in config.keys():
        callbacks += [f() for f in config["additional_callbacks"]]

    trainer = Trainer(precision=config["precision"], accelerator="gpu", logger=logger, callbacks=callbacks,
                      min_epochs=config["min_epochs"], max_epochs=config["max_epochs"], max_time=config.get("max_time"),
                      auto_lr_find=False, gradient_clip_val=config.get("gradient_clip_val", 0.1), )
    trainer.fit(model, dataset)


def tune_model(config: Config):
    manage_dataset_preprocessing(config.preprocessing_args)
    config_dict = config.config_dict
    num_samples = config_dict["tune_runs"]

    parallel_runs = config_dict.get("parallel_runs", 1)
    if config_dict["dataloader_implementation_variant"] == "SHARED-RUST":
        train_ref, val_ref = load_into_ray_shared_memory(config_dict["path"], config_dict["seq_len"],
                                                         config_dict["num_features"])
    else:
        train_ref, val_ref = None, None
    del config_dict["tune_runs"]
    del config_dict["parallel_runs"]
    trainable = tune.with_parameters(start_train, experiment_name=config_dict["experiment_name"], train_ref=train_ref,
                                     val_ref=val_ref)
    tuner = tune.Tuner(
        tune.with_resources(trainable, resources={"cpu": cpu_count() / parallel_runs, "gpu": 1 / parallel_runs}),
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            num_samples=num_samples,
            trial_dirname_creator=lambda x: "".join(RandomWord().random_words(4))
        ),
        run_config=train.RunConfig(
            checkpoint_config=train.CheckpointConfig(checkpoint_frequency=0, num_to_keep=1)
        ),
        param_space=config_dict,
    )
    results = tuner.fit()
    res_conf = results.get_best_result().config
    print(res_conf)


if __name__ == '__main__':
    mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
    conf = Config.from_py(sys.argv[1])
    manage_dataset_preprocessing(conf.config_dict)
    start_train(conf.config_dict, "asdasd")
