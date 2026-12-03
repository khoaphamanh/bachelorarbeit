"""Wavegram-Logmel-CNN14 regressor of the pann approach.

The backbone follows Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks for
Audio Pattern Recognition" (2020, https://github.com/qiuqiangkong/audioset_tagging_cnn),
without its AudioSet classification head. Attribute names are kept so that the saved state
dicts in ``pretrained_models/pann`` still load.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchlibrosa.stft import LogmelFilterBank, Spectrogram


def init_layer(layer):
    """Initialise a linear or convolutional layer with Xavier weights and zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn):
    """Initialise a batch norm layer as identity."""
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvPreWavBlock(nn.Module):
    """Two 1D convolutions (second one dilated) followed by max pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, dilation=2, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        for layer in (self.conv1, self.conv2):
            init_layer(layer)
        for bn in (self.bn1, self.bn2):
            init_bn(bn)

    def forward(self, x, pool_size):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.max_pool1d(x, kernel_size=pool_size)


class ConvBlock(nn.Module):
    """Two 3x3 convolutions followed by average and/or max pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        for layer in (self.conv1, self.conv2):
            init_layer(layer)
        for bn in (self.bn1, self.bn2):
            init_bn(bn)

    def forward(self, x, pool_size=(2, 2), pool_type="avg"):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "max":
            return F.max_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg":
            return F.avg_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg+max":
            return F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        raise ValueError(f"unknown pool_type {pool_type!r}")


class WavegramLogmelCnn14(nn.Module):
    """CNN14 on the concatenation of a learned wavegram and a log mel spectrogram.

    Maps a signal ``(N, samples)`` to a 2048-dimensional embedding.
    """

    def __init__(self, sample_rate, window_size, hop_size, mel_bins, fmin, fmax):
        super().__init__()
        # Wavegram branch
        self.pre_conv0 = nn.Conv1d(1, 64, kernel_size=11, stride=5, padding=5, bias=False)
        self.pre_bn0 = nn.BatchNorm1d(64)
        self.pre_block1 = ConvPreWavBlock(64, 64)
        self.pre_block2 = ConvPreWavBlock(64, 128)
        self.pre_block3 = ConvPreWavBlock(128, 128)
        self.pre_block4 = ConvBlock(in_channels=4, out_channels=64)

        # Log mel spectrogram branch (frozen feature extractors)
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size,
                                                 window="hann", center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin,
                                                 fmax=fmax, ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)

        # CNN14 trunk
        self.conv_block1 = ConvBlock(in_channels=1, out_channels=64)
        self.conv_block2 = ConvBlock(in_channels=128, out_channels=128)
        self.conv_block3 = ConvBlock(in_channels=128, out_channels=256)
        self.conv_block4 = ConvBlock(in_channels=256, out_channels=512)
        self.conv_block5 = ConvBlock(in_channels=512, out_channels=1024)
        self.conv_block6 = ConvBlock(in_channels=1024, out_channels=2048)

        init_layer(self.pre_conv0)
        init_bn(self.pre_bn0)
        init_bn(self.bn0)

    def forward(self, x):
        """Embed signals ``(N, samples)`` into ``(N, 2048)``."""
        # Wavegram
        a1 = F.relu_(self.pre_bn0(self.pre_conv0(x[:, None, :])))
        a1 = self.pre_block1(a1, pool_size=4)
        a1 = self.pre_block2(a1, pool_size=4)
        a1 = self.pre_block3(a1, pool_size=4)
        a1 = a1.reshape((a1.shape[0], -1, 32, a1.shape[-1])).transpose(2, 3)
        a1 = self.pre_block4(a1, pool_size=(2, 1))

        # Log mel spectrogram (N, 1, time, mel), normalised per mel bin
        h = self.logmel_extractor(self.spectrogram_extractor(x))
        h = self.bn0(h.transpose(1, 3)).transpose(1, 3)
        h = self.conv_block1(h, pool_size=(2, 2), pool_type="avg")

        # Concatenate both branches along the channels
        h = torch.cat((h, a1), dim=1)
        for block, pool_size in ((self.conv_block2, (2, 2)), (self.conv_block3, (2, 2)), (self.conv_block4, (2, 2)),
                                 (self.conv_block5, (2, 2)), (self.conv_block6, (1, 1))):
            h = F.dropout(h, p=0.2, training=self.training)
            h = block(h, pool_size=pool_size, pool_type="avg")
        h = F.dropout(h, p=0.2, training=self.training)

        # Global pooling: mean over frequency, max + mean over time
        h = torch.mean(h, dim=3)
        h = torch.max(h, dim=2)[0] + torch.mean(h, dim=2)
        return F.dropout(h, p=0.5, training=self.training)


class PannRegressor(nn.Module):
    """Two Wavegram-Logmel-CNN14 (horizontal and vertical channel) with a regression head."""

    def __init__(self, drop, sample_rate=25600):
        super().__init__()
        kwargs = dict(sample_rate=sample_rate, window_size=1024, hop_size=320, mel_bins=64,
                      fmin=0, fmax=sample_rate // 2)
        self.model_1 = WavegramLogmelCnn14(**kwargs)
        self.model_2 = WavegramLogmelCnn14(**kwargs)
        self.fc1 = nn.Linear(4096, 512)
        self.drop_out = nn.Dropout(p=drop)
        self.fc2 = nn.Linear(512, 1)

    def forward(self, x_hor, x_ver):
        """Predict the scaled RUL from the horizontal and vertical signals ``(N, samples)``."""
        x = torch.cat((self.model_1(x_hor), self.model_2(x_ver)), dim=1)
        return self.fc2(self.drop_out(self.fc1(x)))
