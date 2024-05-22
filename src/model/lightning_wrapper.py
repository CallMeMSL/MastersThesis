from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F
from lightning.pytorch.utilities.types import STEP_OUTPUT
from pytorch_lightning import LightningModule
from torch import nn, Tensor

from src.model.zoo.DualAttentionTransformer import DualAttentionTransformer, DualAttentionTransformerVanillaEncoding
from src.model.zoo.FFNGaussian import GaussianFFNTransformer
from src.model.zoo.FFNTransformer import FFNTransformer
from src.model.zoo.GaussianTransformer import GaussianTransformer
from src.model.zoo.SimpleTransformer import SimpleTransformer, SoftmaxTransformer
from src.model.zoo.TypeNet import TypeNet
from src.util import approximate_eer


class ModelVariant(Enum):
    TypeNetLSTM = TypeNet
    SimpleTransformer = SimpleTransformer
    SoftmaxTransformer = SoftmaxTransformer
    GaussianTransformer = GaussianTransformer
    FFNTransformer = FFNTransformer
    GaussianFFNTransformer = GaussianFFNTransformer
    DualAttentionTransformer = DualAttentionTransformer
    DualAttentionTransformerVanillaEncoding = DualAttentionTransformerVanillaEncoding


class KeystrokeRecognitionLightningModel(LightningModule):

    def __init__(self, model_variant: ModelVariant | str | nn.Module, lr=.001, margin=1, **kwargs: Any):
        super().__init__()
        self.save_hyperparameters()

        if isinstance(model_variant, ModelVariant):
            self.model = model_variant.value(**kwargs)
        elif isinstance(model_variant, str):
            self.model = ModelVariant[model_variant].value(**kwargs)
        elif isinstance(model_variant, nn.Module):
            self.model = model_variant
        else:
            raise ValueError("model_variant must be either ModelVariant, str or nn.Module")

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
