from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn, Tensor

from src.util import approximate_eer

from src.model.zoo.TypeNet import TypeNet


class ModelVariant(Enum):
    TypeNetLSTM = TypeNet


class KeystrokeRecognitionLightningModel(LightningModule):

    def __init__(self, model_variant: ModelVariant | nn.Module, lr=.001, margin=1, **kwargs: Any):
        super().__init__()
        self.save_hyperparameters()

        # either pass a model variant and let the class instantiate it, or pass an already instantiated model
        if model_variant in ModelVariant:
            self.model = model_variant.value(**kwargs)
        else:
            assert isinstance(model_variant, nn.Module)
            self.model = model_variant

        self.lr = lr
        self.loss = nn.TripletMarginLoss(margin=margin)

        self._eer_impostor_scores = []
        self._eer_genuine_scores = []

    def forward(self, x, *args: Any, **kwargs: Any) -> Tensor:  # passing x is necessary, rest depends on model
        return self.model(x, *args, **kwargs)

    def training_step(self, batch, batch_idx, **kwargs: Any) -> STEP_OUTPUT:
        # batch_dim = [3, batch_size, sequence_length, feature_dim]
        a, p, n = batch
        batch_size = a.shape[0]
        repackaged_batch = torch.cat((a, p, n))
        res = self.forward(repackaged_batch)
        anchor, positive, negative = torch.split(res, batch_size)
        loss = self.loss(anchor, positive, negative)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        l2_reg = sum(torch.norm(m.weight.data, 2)
                     for m in self.modules()
                     if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)))
        self.log("train_weights_l2_norm", l2_reg)
        super().on_train_epoch_end()

    def validation_step(self, batch, batch_idx, **kwargs: Any) -> STEP_OUTPUT:
        a, p, n = batch
        batch_size = a.shape[0]
        repackaged_batch = torch.cat((a, p, n))
        res = self.forward(repackaged_batch)
        anchor, positive, negative = torch.split(res, batch_size)
        loss = self.loss(anchor, positive, negative)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        self._eer_impostor_scores.append(F.pairwise_distance(anchor, negative))
        self._eer_genuine_scores.append(F.pairwise_distance(anchor, positive))
        return loss

    def on_validation_epoch_end(self):
        all_genuine_dist = torch.cat(self._eer_genuine_scores)
        all_impostor_dist = torch.cat(self._eer_impostor_scores)

        self.log("val_mean_genuine_score", torch.mean(all_genuine_dist))
        self.log("val_mean_impostor_score", torch.mean(all_impostor_dist))

        eer = approximate_eer(all_genuine_dist, all_impostor_dist)
        self.log("val_eer", eer)

        self._eer_genuine_scores.clear()
        self._eer_impostor_scores.clear()

    def configure_optimizers(self) -> Any:
        return torch.optim.Adam(self.parameters(), lr=self.lr)
