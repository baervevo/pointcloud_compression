import torch
import torch.nn.functional as F
from torch import nn

import torch
import torch.nn.functional as F
from torch import nn


class ResBlock2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(x + out, inplace=True)


class RangeImageAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 5, *, latent_channels: int):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            ResBlock2d(16),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock2d(32),
            nn.Conv2d(32, latent_channels, kernel_size=3, stride=1, padding=1),
        )

        self.decoder_block1 = nn.Sequential(
            nn.Conv2d(latent_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_block2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_out = nn.Conv2d(16, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = x.shape[-2], x.shape[-1]

        latent = self.encoder(x)

        y = F.interpolate(latent, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.decoder_block1(y)
        y = F.interpolate(y, size=(height, width), mode="bilinear", align_corners=False)
        y = self.decoder_block2(y)
        recon = self.decoder_out(y)

        return recon, latent
