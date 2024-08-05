from typing import Callable, List, Optional, Type, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from src.model.zoo.Perceptron import StaticMLPBlockRecSkip


class SimpleConv1d(nn.Module):

    def __init__(self, seq_len, num_features: int, output_dim: int, **kwargs):
        super().__init__()
        self.conv = nn.Conv1d(seq_len, output_dim, num_features)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        x = x.squeeze()
        return x


class FeatureChannelConv1d(nn.Module):
    """
    Conv1d with features channel.

    """

    def __init__(self, seq_len, num_features: int, output_dim: int, **kwargs):
        super().__init__()

        chan_1 = 8
        chan_2 = 16
        chan_3 = 32
        chan_comb = chan_1 + chan_2 + chan_3
        f_conv_channels = chan_comb * 2

        pooling_size = 3
        pool_out = seq_len // pooling_size
        f_conv_out = pool_out - 1

        self.convs = nn.ModuleList([
            nn.Conv1d(num_features, chan_1, 1, padding=0),
            nn.Conv1d(num_features, chan_2, 3, padding=1),
            nn.Conv1d(num_features, chan_3, 5, padding=2)
        ])
        self.pool = nn.MaxPool1d(pooling_size)
        self.final_conv = nn.Conv1d(chan_comb, f_conv_channels, 2)
        # self.descriptor = StaticMLPBlockRecSkip(f_conv_channels * f_conv_out, 5, 0.1, F.gelu)
        self.fc = nn.Linear(f_conv_channels * f_conv_out, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 1)
        x = torch.cat([conv(x) for conv in self.convs], dim=1)
        x = F.gelu(x)
        x = self.pool(x)
        x = self.final_conv(x)
        x = F.gelu(x)
        x = x.flatten(start_dim=1)
        # x = self.descriptor(x)
        x = self.fc(x)
        return x


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv1d:
    """3x3 convolution with padding"""
    return nn.Conv1d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv1d:
    """1x1 convolution"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            groups: int = 1,
            base_width: int = 64,
            dilation: int = 1,
            norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm1d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition" https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
            groups: int = 1,
            base_width: int = 64,
            dilation: int = 1,
            norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm1d
        width = int(planes * (base_width / 64.0)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet1d(nn.Module):
    def __init__(
            self,
            block: Type[Union[BasicBlock, Bottleneck]],
            layers: List[int],
            num_features: int,
            output_dim: int = 1000,
            zero_init_residual: bool = False,
            groups: int = 1,
            width_per_group: int = 64,
            replace_stride_with_dilation: Optional[List[bool]] = None,
            norm_layer: Optional[Callable[..., nn.Module]] = None,
            **kwargs
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm1d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError(
                "replace_stride_with_dilation should be None "
                f"or a 3-element tuple, got {replace_stride_with_dilation}"
            )
        self.groups = groups
        self.base_width = width_per_group
        self.num_features = num_features
        self.conv1 = nn.Conv1d(self.num_features, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=self.num_features, stride=2, padding=1)
        planes = 64
        self.layer1 = self._make_layer(block, planes, layers[0])
        if len(layers) > 1:
            planes = 128
            self.layer2 = self._make_layer(block, planes, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        else:
            self.layer2 = nn.Identity()
        if len(layers) > 2:
            planes = 256
            self.layer3 = self._make_layer(block, planes, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        else:
            self.layer3 = nn.Identity()
        if len(layers) > 3:
            planes = 512
            self.layer4 = self._make_layer(block, planes, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        else:
            self.layer4 = nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(planes * block.expansion, output_dim)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck) and m.bn3.weight is not None:
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock) and m.bn2.weight is not None:
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

    def _make_layer(
            self,
            block: Type[Union[BasicBlock, Bottleneck]],
            planes: int,
            blocks: int,
            stride: int = 1,
            dilate: bool = False,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = [block(
            self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer
        )]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def _forward_impl(self, x: Tensor) -> Tensor:
        x = torch.permute(x, (0, 2, 1))
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.squeeze(x, 2)  # previously x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


class FFNResNet(nn.Module):

    def __init__(
            self,
            block: Type[Union[BasicBlock, Bottleneck]],
            layers: List[int],
            num_features: int,
            output_dim: int = 128,
            zero_init_residual: bool = False,
            groups: int = 1,
            width_per_group: int = 64,
            replace_stride_with_dilation: Optional[List[bool]] = None,
            norm_layer: Optional[Callable[..., nn.Module]] = None,
            connection_dim: int = 1000,
            ffn_hid_dim: int = 1500,
            ffn_dropout: float = 0.2,
            **kwargs
    ) -> None:
        super().__init__()

        self.resnet = ResNet1d(block, layers, num_features, connection_dim, zero_init_residual, groups, width_per_group,
                               replace_stride_with_dilation, norm_layer)

        self.ffn = nn.Sequential(
            nn.Linear(connection_dim, ffn_hid_dim),
            nn.ReLU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(ffn_hid_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.resnet(x)
        x = self.ffn(x)
        return x


if __name__ == "__main__":
    model = FeatureChannelConv1d(30, num_features=5, output_dim=128)
    t = torch.randn(64, 30, 5)
    y = model(t)
    print(y.shape)
