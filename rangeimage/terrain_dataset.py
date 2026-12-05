"""PyTorch Dataset over the real-terrain scanning pipeline.

Indexes into (terrain world, driving-path waypoint) pairs across one or
more requested worlds and returns the same `(5, H, W)` tensor shape
`RangeImageDataset` does, so it's a drop-in alternative (or addition)
data source for `train.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from rangeimage.channels import build_multichannel_image
from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    LIVOX_MID360_H_FOV,
    cast_terrain_scan,
    generate_rover_path,
    load_terrain_mesh,
)

_CHANNELS = ("range", "occupancy", "normals")


class TerrainRangeImageDataset(Dataset):
    def __init__(
        self,
        worlds: tuple[str, ...],
        width: int = 320,
        height: int = 64,
        base_seed: int = 0,
        v_fov: tuple[float, float] = (-7.0, 15.0),
        gazebo_simulation_root: Path = DEFAULT_GAZEBO_SIMULATION_ROOT,
    ) -> None:
        """`v_fov` defaults to the empirically-verified informative band
        (real max hit elevation measured at 12.9 degrees across the open
        worlds), not the sensor's full `LIVOX_MID360_V_FOV` - training
        images would otherwise spend most of their rows on permanently
        empty sky. `cast_terrain_scan`'s own default stays the full
        sensor spec; only this dataset narrows it.
        """
        self.width = width
        self.height = height
        self.base_seed = base_seed
        self.v_fov = v_fov

        self._meshes = {}
        self._flat_index: list[tuple[str, tuple[float, float, float, float]]] = []
        for world in worlds:
            mesh = load_terrain_mesh(world, gazebo_simulation_root)
            self._meshes[world] = mesh
            path = generate_rover_path(world, mesh, gazebo_simulation_root=gazebo_simulation_root)
            self._flat_index.extend((world, pose) for pose in path)

    def __len__(self) -> int:
        return len(self._flat_index)

    def __getitem__(self, index: int) -> torch.Tensor:
        world, pose = self._flat_index[index]
        mesh = self._meshes[world]

        points = cast_terrain_scan(
            mesh,
            pose,
            self.width,
            self.height,
            h_fov=LIVOX_MID360_H_FOV,
            v_fov=self.v_fov,
            seed=self.base_seed + index,
        )
        image = build_multichannel_image(
            points,
            self.width,
            self.height,
            LIVOX_MID360_H_FOV,
            self.v_fov,
            channels=_CHANNELS,
        )
        image = np.nan_to_num(image, nan=0.0)

        return torch.from_numpy(image).permute(2, 0, 1).contiguous().float()
