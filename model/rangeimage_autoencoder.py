import torch
import torch.nn.functional as F
from torch import nn


class WrapAwareConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self._pad = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad > 0:
            x = F.pad(x, (self._pad, self._pad, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, self._pad, self._pad), mode="constant", value=0.0)
        return self.conv(x)


class RangeImageAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 5, *, latent_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            WrapAwareConv2d(in_channels, 16, kernel_size=3, stride=2),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(inplace=True),
            WrapAwareConv2d(16, 32, kernel_size=3, stride=2),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(inplace=True),
            WrapAwareConv2d(32, latent_channels, kernel_size=3, stride=1),
        )
        self.decoder_block1 = nn.Sequential(
            WrapAwareConv2d(latent_channels, 32, kernel_size=3, stride=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(inplace=True),
        )
        self.decoder_block2 = nn.Sequential(
            WrapAwareConv2d(32, 16, kernel_size=3, stride=1),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(inplace=True),
        )
        self.decoder_out = WrapAwareConv2d(16, in_channels, kernel_size=3, stride=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = x.shape[-2], x.shape[-1]
        latent = self.encoder(x)
        y = F.interpolate(latent, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.decoder_block1(y)
        y = F.interpolate(y, size=(height, width), mode="bilinear", align_corners=False)
        y = self.decoder_block2(y)
        recon = self.decoder_out(y)
        return recon, latent
