import torch
import torch.nn.functional as F
from torch import nn


class RangeImageAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 5, *, latent_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, latent_channels, kernel_size=3, stride=1, padding=1),
        )
        self.decoder_block1 = nn.Sequential(
            nn.Conv2d(latent_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_block2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder_out = nn.Conv2d(16, in_channels, kernel_size=3, stride=1, padding=1)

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
