from enum import Enum
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.utilities.types import STEP_OUTPUT
from pytorch_lightning import LightningModule
from torch import nn, Tensor

from src.model.zoo.DualAttentionTransformer import DualAttentionTransformer, DualAttentionTransformerVanillaEncoding
from src.model.zoo.FFNGaussian import GaussianFFNTransformer
from src.model.zoo.FFNTransformer import FFNTransformer
from src.model.zoo.GaussianTransformer import GaussianTransformer
from src.model.zoo.Perceptron import MLP
from src.model.zoo.Resnet1d import ResNet1d, FFNResNet
from src.model.zoo.SimpleTransformer import SimpleTransformer, SoftmaxTransformer
from src.model.zoo.TypeNet import TypeNet
from src.util import approximate_eer, plot_grad_flow
import mlflow


class ModelVariant(Enum):
    TypeNetLSTM = TypeNet
    SimpleTransformer = SimpleTransformer
    SoftmaxTransformer = SoftmaxTransformer
    GaussianTransformer = GaussianTransformer
    FFNTransformer = FFNTransformer
    GaussianFFNTransformer = GaussianFFNTransformer
    DualAttentionTransformer = DualAttentionTransformer
    DualAttentionTransformerVanillaEncoding = DualAttentionTransformerVanillaEncoding
    MLP = MLP
    ResNet = ResNet1d
    FFNResNet = FFNResNet


class KeystrokeRecognitionLightningModel(LightningModule):

    def __init__(self, model_variant: ModelVariant | str | nn.Module, lr=.001, margin=1, custom_optimizer=None,
                 lr_reduction_factor=0.3, lr_reduction_patience=10, plot_gradient_flow=False, **kwargs: Any):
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
        self.custom_optimizer = custom_optimizer if custom_optimizer is not None else torch.optim.Adam
        self.loss = nn.TripletMarginLoss(margin=margin)
        self.min_val_eer = 1
        self.plot_gradient_flow = plot_gradient_flow

        self.lr_reduction_factor = lr_reduction_factor
        self.lr_reduction_patience = lr_reduction_patience

        self._eer_impostor_scores = []
        self._eer_genuine_scores = []

    def forward(self, x, *args: Any, **kwargs: Any) -> Tensor:  # passing x is necessary, rest depends on model
        return self.model(x, *args, **kwargs)

    def on_train_start(self) -> None:
        model_parameters = filter(lambda p: p.requires_grad, self.model.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        self.log("trainable_params", params)

    def training_step(self, batch, batch_idx, **kwargs: Any) -> STEP_OUTPUT:
        # batch_dim = [3, batch_size, sequence_length, feature_dim]
        a, p, n = batch
        batch_size = a.shape[0]
        repackaged_batch = torch.cat((a, p, n))
        res = self.forward(repackaged_batch)
        anchor, positive, negative = torch.split(res, batch_size)
        loss = self.loss(anchor, positive, negative)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        if self.plot_gradient_flow:
            fig = plot_grad_flow(self.model.named_parameters())
            mlflow.log_figure(fig, "gradient_flow.png")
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
        if 0.0001 < eer < self.min_val_eer:
            self.min_val_eer = eer
            self.log("min_val_eer", eer)

        self._eer_genuine_scores.clear()
        self._eer_impostor_scores.clear()

    def configure_optimizers(self) -> Any:
        opt = self.custom_optimizer(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min',
                                                               factor=self.lr_reduction_factor,
                                                               patience=self.lr_reduction_patience, verbose=True)
        return {
            'optimizer': opt,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
            }
        }
