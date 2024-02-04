import sys

import mlflow
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger

from src.data.Aalto import AaltoDataModule
from src.model.lightning_wrapper import KeystrokeRecognitionLightningModel
from training.v1.defs import Config


def start_train(config: Config):
    config_dict = config.config_dict
    model = KeystrokeRecognitionLightningModel(**config_dict)
    dataset = AaltoDataModule(**config_dict)
    mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
    logger = MLFlowLogger(experiment_name="Masters Thesis",
                          tracking_uri="https://mlflow.infra.deepsign.de",
                          run_name=config.train_name,
                          log_model="all")
    early_stopping = EarlyStopping(monitor="val_loss", patience=10, check_finite=True, mode="min")
    save_models = ModelCheckpoint(monitor="val_eer", save_last=True, save_top_k=4, mode="min")
    callbacks = [early_stopping, save_models]

    trainer = Trainer(precision=config_dict["precision"], accelerator="gpu", logger=logger, callbacks=callbacks,
                      min_epochs=10,
                      max_epochs=1000, auto_lr_find=False)
    trainer.fit(model, dataset)


if __name__ == '__main__':
    conf = Config.from_toml(sys.argv[1])
    start_train(conf)
