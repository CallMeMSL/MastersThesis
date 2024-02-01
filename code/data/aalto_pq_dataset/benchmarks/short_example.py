import pytorch_lightning as pl

from src.datasets.Aalto import AaltoDataModule, AaltoDatasetVariant, AaltoDataLoaderVariant
from src.modelZoo.lightning_wrapper import KeystrokeRecognitionLightningModel, ModelVariant

BATCH_SIZE = 32

test_dataset_hyperparams = {
    'sequence_len': 30,
    'num_features': 5,
    'samples_per_user': 15,
    'num_different_tests': 60,
    'num_users': 30,
    'batch_size': BATCH_SIZE
}

TypeNetLSTM_params = {
    'feature_emb_dim': test_dataset_hyperparams["num_features"],
    'output_dim': 128,
    'between_lstm_dropout': .5,
    'inter_lstm_dropout': .2,
    'seq_len': test_dataset_hyperparams["sequence_len"]
}

train_params = {
    'lr': .5,
    'num_epochs': 1,
}

config = test_dataset_hyperparams | TypeNetLSTM_params | train_params

#############################################
# Rust
#############################################

aalto_data_module = AaltoDataModule(config["batch_size"], 30, None, 5,
                                    dataset_variant=AaltoDatasetVariant.RUST,
                                    dataloader_variant=AaltoDataLoaderVariant.RUST,
                                    num_workers=5)
model = KeystrokeRecognitionLightningModel(ModelVariant.TypeNetLSTM, **config)
trainer = pl.Trainer(accelerator="auto",
                     devices=1,
                     check_val_every_n_epoch=1,
                     max_epochs=config["num_epochs"])
trainer.fit(model, aalto_data_module)


# gc cleanup
del aalto_data_module
del model
del trainer

#############################################
# Python
#############################################

aalto_data_module = AaltoDataModule(config["batch_size"], 30, None, 5,
                                    dataset_variant=AaltoDatasetVariant.PYTHON,
                                    dataloader_variant=AaltoDataLoaderVariant.PYTORCH,
                                    num_workers=0)
model = KeystrokeRecognitionLightningModel(ModelVariant.TypeNetLSTM, **config)
trainer = pl.Trainer(accelerator="auto",
                     devices=1,
                     check_val_every_n_epoch=1,
                     max_epochs=config["num_epochs"])
trainer.fit(model, aalto_data_module)
