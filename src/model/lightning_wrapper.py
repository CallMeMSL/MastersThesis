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
from src.model.zoo.Perceptron import MLP, StaticDimMLP, FixedStaticDimMLP
from src.model.zoo.Resnet1d import ResNet1d, FFNResNet, SimpleConv1d
from src.model.zoo.Convolutions import LittleConvs, MoreConvs, LittleConvsMLP, AaltoEmbMiniConv
from src.model.zoo.SimpleTransformer import SimpleTransformer, SoftmaxTransformer
from src.model.zoo.TypeNet import TypeNet, TypeNetMLP, TypeNetUnpadded
from src.util import approximate_eer


class ModelVariant(Enum):
    TypeNetLSTM = TypeNet
    TypeNetUnpadded = TypeNetUnpadded
    SimpleTransformer = SimpleTransformer
    SoftmaxTransformer = SoftmaxTransformer
    GaussianTransformer = GaussianTransformer
    FFNTransformer = FFNTransformer
    GaussianFFNTransformer = GaussianFFNTransformer
    DualAttentionTransformer = DualAttentionTransformer
    DualAttentionTransformerVanillaEncoding = DualAttentionTransformerVanillaEncoding
    MLP = MLP
    StaticDimMLP = StaticDimMLP
    ResNet = ResNet1d
    FFNResNet = FFNResNet
    FixedStaticDimMLP = FixedStaticDimMLP
    SimpleConv = SimpleConv1d
    LittleConvs = LittleConvs
    LittleConvsMLP = LittleConvsMLP
    MoreConvs = MoreConvs
    TypeNetMLP = TypeNetMLP
    AaltoEmbMiniConv = AaltoEmbMiniConv


class ModelWithKeyEncoder(nn.Module):

    def __init__(self, model: nn.Module, key_features, num_features, key_hidden_dim=64, key_hid_layers=1,
                 key_dropout=.1, **kwargs):
        super().__init__()
        self.new_feature_size = num_features - 1 + key_features
        self.model = model(num_features=self.new_feature_size, **kwargs)
        if key_hid_layers > 1:
            key_encoder_layers = [nn.Linear(1, key_hidden_dim), nn.GELU()]
            for _ in range(key_hid_layers - 1):
                key_encoder_layers.append(nn.Linear(key_hidden_dim, key_hidden_dim))
                key_encoder_layers.append(nn.GELU())
                key_encoder_layers.append(nn.Dropout(key_dropout))
            key_encoder_layers.append(nn.Linear(key_hidden_dim, key_features))
            self.key_encoder = nn.Sequential(*key_encoder_layers)
        else:
            self.key_encoder = nn.Sequential(
                nn.Linear(1, key_hidden_dim),
                nn.GELU(),
                nn.Dropout(key_dropout),
                nn.Linear(key_hidden_dim, key_features)
            )

    def forward(self, x):
        key = x[:, :, -1:]
        x = x[:, :, :-1]
        key = self.key_encoder(key)
        x = torch.cat((x, key), dim=-1)
        x = self.model(x)
        return x


class ModelWithKeyEmbeddings(nn.Module):

    def __init__(self, model, num_features, key_embedding_dim, num_embeddings=257, key_loc=-1, **kwargs):
        super().__init__()
        self.key_embedding_dim = key_embedding_dim
        self.new_feature_size = num_features - 1 + key_embedding_dim
        self.embedding = nn.Embedding(num_embeddings, key_embedding_dim)
        self.key_loc = key_loc
        self.model = model(num_features=self.new_feature_size, **kwargs)

    def forward(self, x):
        key = (x[:, :, self.key_loc] * 256).long()
        key = key.clamp(0, 256)
        x = x[:, :, :-1] if self.key_loc == -1 else x[:, :, 1:]
        embeddings = self.embedding(key)
        x = torch.cat((x, embeddings), dim=-1)
        x = self.model(x)
        return x


class KeystrokeRecognitionLightningModel(LightningModule):

    def __init__(self, model_variant: ModelVariant | str | nn.Module, lr=.001, margin=1, custom_optimizer=None,
                 lr_reduction_factor=0.3, lr_reduction_patience=10, swap_loss=False, **kwargs: Any):
        super().__init__()
        self.save_hyperparameters()

        if isinstance(model_variant, ModelVariant):
            self.model = model_variant.value
        elif isinstance(model_variant, str):
            self.model = ModelVariant[model_variant].value
        elif isinstance(model_variant, nn.Module):
            self.model = model_variant
        else:
            raise ValueError("model_variant must be either ModelVariant, str or nn.Module")

        if "key_features" in kwargs:
            self.model = ModelWithKeyEncoder(self.model, **kwargs)
        elif "key_embedding_dim" in kwargs:
            self.model = ModelWithKeyEmbeddings(self.model, **kwargs)
        elif "key_embedding_dim_fixed" in kwargs:
            self.model = ModelWithKeyEmbeddings(self.model, key_loc=0,
                                                key_embedding_dim=kwargs["key_embedding_dim_fixed"], **kwargs)
        else:
            self.model = self.model(**kwargs)

        self.lr = lr
        self.custom_optimizer = custom_optimizer if custom_optimizer is not None else torch.optim.Adam
        self.loss = nn.TripletMarginLoss(margin=margin, swap=swap_loss)
        self.min_val_eer = 1

        self.lr_reduction_factor = lr_reduction_factor
        self.lr_reduction_patience = lr_reduction_patience

        self._eer_impostor_scores = []
        self._eer_genuine_scores = []

    def forward(self, x, *args: Any, **kwargs: Any) -> Tensor:  # passing x is necessary, rest depends on model
        return self.model(x, *args, **kwargs)

    def on_train_start(self) -> None:
        model_parameters = filter(lambda p: p.requires_grad, self.model.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        self.log("trainable_params", float(params))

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
        self.log("val_loss", loss, on_step=False, on_epoch=True)

        self._eer_impostor_scores.append(F.pairwise_distance(anchor, negative))
        self._eer_genuine_scores.append(F.pairwise_distance(anchor, positive))
        return loss

    def on_validation_epoch_end(self):
        all_genuine_dist = torch.cat(self._eer_genuine_scores)
        all_impostor_dist = torch.cat(self._eer_impostor_scores)

        self.log("val_mean_genuine_score", torch.mean(all_genuine_dist))
        self.log("val_mean_impostor_score", torch.mean(all_impostor_dist))

        eer = approximate_eer(all_genuine_dist, all_impostor_dist)
        self.log("val_eer", eer, prog_bar=True)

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


class SlowKeystrokeRecognitionLightningModel(KeystrokeRecognitionLightningModel):
    """
    Same model just no batch repackaging, should make a difference for batch norm
    """

    def __init__(self, *args, **kwargs: Any):
        super().__init__(*args, **kwargs)

    def training_step(self, batch, batch_idx, **kwargs: Any) -> STEP_OUTPUT:
        # batch_dim = [3, batch_size, sequence_length, feature_dim]
        a, p, n = batch
        anchor = self.forward(a)
        positive = self.forward(p)
        negative = self.forward(n)
        loss = self.loss(anchor, positive, negative)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx, **kwargs: Any) -> STEP_OUTPUT:
        a, p, n = batch
        anchor = self.forward(a)
        positive = self.forward(p)
        negative = self.forward(n)
        loss = self.loss(anchor, positive, negative)
        self.log("val_loss", loss, on_step=False, on_epoch=True)

        self._eer_impostor_scores.append(F.pairwise_distance(anchor, negative))
        self._eer_genuine_scores.append(F.pairwise_distance(anchor, positive))
        return loss


if __name__ == '__main__':
    data = torch.randn((63, 30, 5))

    model = KeystrokeRecognitionLightningModel(ModelVariant.LittleConvsMLP, num_features=5, output_dim=128, seq_len=30,
                                               key_embedding_dim_fixed=8)
    o = model(data)
