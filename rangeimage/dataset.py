"""PyTorch Dataset over the synthetic range-image pipeline.

Repeatedly samples the same fixed synthetic room (one distinct seed per
index - different noise/outlier/jitter realization each time, same
geometry), as `(5, H, W)` channel-first float32 tensors (range,
occupancy, normal x/y/z) with NaN replaced by 0.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from rangeimage.channels import build_multichannel_image
from rangeimage.projection import DEFAULT_H_FOV, DEFAULT_V_FOV
from rangeimage.synthetic import generate_synthetic_scene

_CHANNELS = ("range", "occupancy", "normals")


class RangeImageDataset(Dataset):
    def __init__(
        self,
        width: int,
        height: int,
        num_samples: int,
        base_seed: int = 0,
        h_fov: tuple[float, float] = DEFAULT_H_FOV,
        v_fov: tuple[float, float] = DEFAULT_V_FOV,
        oversample: int = 4,
        noise_sigma: float = 0.02,
        outlier_fraction: float = 0.03,
        jitter_frac: float = 0.5,
        max_range: float | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.num_samples = num_samples
        self.base_seed = base_seed
        self.h_fov = h_fov
        self.v_fov = v_fov
        self.oversample = oversample
        self.noise_sigma = noise_sigma
        self.outlier_fraction = outlier_fraction
        self.jitter_frac = jitter_frac
        self.max_range = max_range

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> torch.Tensor:
        scene_kwargs = dict(
            h_fov=self.h_fov,
            v_fov=self.v_fov,
            oversample=self.oversample,
            noise_sigma=self.noise_sigma,
            outlier_fraction=self.outlier_fraction,
            jitter_frac=self.jitter_frac,
            seed=self.base_seed + index,
        )
        if self.max_range is not None:
            scene_kwargs["max_range"] = self.max_range

        points = generate_synthetic_scene(self.width, self.height, **scene_kwargs)
        image = build_multichannel_image(
            points, self.width, self.height, self.h_fov, self.v_fov, channels=_CHANNELS
        )
        image = np.nan_to_num(image, nan=0.0)

        return torch.from_numpy(image).permute(2, 0, 1).contiguous().float()
