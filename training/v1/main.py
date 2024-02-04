import sys
import os
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger
from pl_bolts.callbacks import ORTCallback

from src.data.Aalto import AaltoDataModule
from src.model.lightning_wrapper import KeystrokeRecognitionLightningModel
from training.v1.defs import Config


def start_train(config: Config):
    logger = MLFlowLogger(experiment_name="Masters Thesis",
                          tracking_uri="https://mlflow.infra.deepsign.de",
                          run_name=config.train_name,
                          log_model="all")
    early_stopping = EarlyStopping(monitor="val_loss", patience=10, check_finite=True, mode="min")
    save_models = ModelCheckpoint(monitor="val_loss", save_last=True, save_top_k=4, mode="min")
    config_dict = config.config_dict

    callbacks = [early_stopping, save_models]
    if config_dict['compile_model']:
        callbacks.append(ORTCallback())

    model = KeystrokeRecognitionLightningModel(**config_dict)
    dataset = AaltoDataModule(**config_dict)
    trainer = Trainer(precision="bf16", accelerator="gpu", logger=logger, **config.train_args,
                      callbacks=callbacks, min_epochs=10, max_epochs=1000,
                      auto_lr_find=False)
    trainer.fit(model, dataset)


if __name__ == '__main__':
    os.chdir("../")
    os.chdir("../")
    conf = Config.from_toml(sys.argv[1])
    start_train(conf)
