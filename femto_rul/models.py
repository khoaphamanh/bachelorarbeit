"""EfficientNet-B0 based models of im_CNN and ts_im_CNN.

Attribute names are kept from the original implementation so that the saved state dicts
in ``pretrained_models/<approach>`` still load.
"""

import torch
from torch import nn
from torchvision.models import efficientnet_b0

EMBED_FEATURES = 1280  # output features of the EfficientNet-B0 backbone


def efficientnet_backbone(in_channels=2):
    """Return an untrained EfficientNet-B0 whose stem accepts ``in_channels`` channels."""
    model = efficientnet_b0()
    model.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
    return model


def image_regressor(drop):
    """EfficientNet-B0 with a single-output regression head (im_CNN)."""
    model = efficientnet_backbone()
    model.classifier = nn.Sequential(nn.Dropout(p=drop, inplace=True), nn.Linear(EMBED_FEATURES, 1))
    return model


class StemBlock1d(nn.Module):
    """Strided stem convolution of the time series branch."""

    def __init__(self, in_channels, out_channels, w_size):
        super().__init__()
        kernel_size, stride, padding = (11, 5, 5) if w_size == 25600 else (5, 2, 2)
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batchnorm1d = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.batchnorm1d(self.conv1d(x)))


class ConvBlock1d(nn.Module):
    """Two 1D convolutions followed by max pooling by 4."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1d_1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batchnorm1d_1 = nn.BatchNorm1d(out_channels)
        self.relu_1 = nn.ReLU()
        self.conv1d_2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batchnorm1d_2 = nn.BatchNorm1d(out_channels)
        self.relu_2 = nn.ReLU()
        self.maxpool1d = nn.MaxPool1d(kernel_size=4)

    def forward(self, x):
        x = self.relu_1(self.batchnorm1d_1(self.conv1d_1(x)))
        x = self.relu_2(self.batchnorm1d_2(self.conv1d_2(x)))
        return self.maxpool1d(x)


class ConvBlock2d(nn.Module):
    """Two 2D convolutions followed by 2x2 max pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv2d_1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batchnorm2d_1 = nn.BatchNorm2d(out_channels)
        self.relu_1 = nn.ReLU()
        self.conv2d_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batchnorm2d_2 = nn.BatchNorm2d(out_channels)
        self.relu_2 = nn.ReLU()
        self.maxpool2d = nn.MaxPool2d(kernel_size=(2, 2))

    def forward(self, x):
        x = self.relu_1(self.batchnorm2d_1(self.conv2d_1(x)))
        x = self.relu_2(self.batchnorm2d_2(self.conv2d_2(x)))
        return self.maxpool2d(x)


class WaveformBranch(nn.Module):
    """Wavegram-like branch: 1D convolutions, reshaped into a 2D map, then 2D convolutions.

    Maps a window ``(N, 2, w_size)`` to a feature vector ``(N, 1280)``.
    """

    def __init__(self, w_size):
        super().__init__()
        self.conv1d_1 = StemBlock1d(2, 128, w_size)
        if w_size == 25600:
            self.conv1d_2 = nn.Sequential(ConvBlock1d(128, 128), ConvBlock1d(128, 128))
        else:
            self.conv1d_2 = ConvBlock1d(128, 128)
        self.conv1d_3 = ConvBlock1d(128, 128)
        self.conv2d_1 = ConvBlock2d(4, 128)
        self.conv2d_2 = ConvBlock2d(128, 128)
        self.conv2d_3 = ConvBlock2d(128, 128)
        self.conv2d_4 = ConvBlock2d(128, 128)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.conv1d_3(self.conv1d_2(self.conv1d_1(x)))
        x = x.reshape(x.shape[0], -1, 32, x.shape[-1]).transpose(2, 3)  # (N, 4, time, 32)
        x = self.conv2d_4(self.conv2d_3(self.conv2d_2(self.conv2d_1(x))))
        return self.flatten(x)


class TimeSeriesImageRegressor(nn.Module):
    """Regressor of ts_im_CNN: concatenates time series and image features."""

    def __init__(self, drop, w_size):
        super().__init__()
        self.model_3d = efficientnet_backbone()
        self.model_3d.classifier = nn.Identity()
        self.model_1d = WaveformBranch(w_size=w_size)
        self.drop = nn.Dropout(p=drop)
        self.fc = nn.Linear(2 * EMBED_FEATURES, 1)

    def forward(self, x_1d, x_3d):
        """Predict the scaled RUL from windows ``x_1d`` and their images ``x_3d``."""
        x = torch.cat((self.model_1d(x_1d), self.model_3d(x_3d)), dim=1)
        return self.fc(self.drop(x))
