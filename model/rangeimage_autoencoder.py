import torch
import torch.nn.functional as F
from torch import nn


class WrapAwareConv2d(nn.Module):
    """Conv2d padded circularly across azimuth (width), with ordinary
    zero padding across elevation (height).

    The range image's horizontal axis is the sensor's azimuth, which
    genuinely wraps at 360 degrees (column 0 is adjacent to the last
    column, not a hard edge); its vertical axis is elevation, a fixed,
    bounded FOV that does not wrap. A plain `Conv2d(padding=1)` zero-pads
    both, inventing a fake seam at azimuth 0/360 where none exists.
    """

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
            nn.ReLU(inplace=True),
            WrapAwareConv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            WrapAwareConv2d(32, latent_channels, kernel_size=3, stride=1),
        )
        self.decoder_block1 = nn.Sequential(
            WrapAwareConv2d(latent_channels, 32, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_block2 = nn.Sequential(
            WrapAwareConv2d(32, 16, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_out = WrapAwareConv2d(16, in_channels, kernel_size=3, stride=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = x.shape[-2], x.shape[-1]

        latent = self.encoder(x)

        y = F.interpolate(latent, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.decoder_block1(y)
        # The final upsample targets the exact input size rather than a
        # second blind scale_factor=2: two stride-2 convs in the encoder
        # only exactly invert to a 4x upsample when height and width are
        # each divisible by 4; targeting the real size handles any input.
        y = F.interpolate(y, size=(height, width), mode="bilinear", align_corners=False)
        y = self.decoder_block2(y)
        recon = self.decoder_out(y)

        return recon, latent
