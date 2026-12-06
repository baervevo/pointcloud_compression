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
import tqdm
from torch.utils.data import Dataset

from rangeimage.channels import build_multichannel_image
from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    LIVOX_MID360_H_FOV,
    LIVOX_MID360_V_FOV,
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
        step: float = 2.0,
        v_fov: tuple[float, float] | None = None,
        v_fov_margin_deg: float = 3.0,
        gazebo_simulation_root: Path = DEFAULT_GAZEBO_SIMULATION_ROOT,
    ) -> None:
        """`step` is the driving path's waypoint spacing in meters
        (passed straight through to `generate_rover_path`): a smaller
        `step` gives more, denser samples along each requested world's
        real path.

        `v_fov`, left `None`, is measured from the requested worlds'
        own real driving paths rather than guessed once from a few
        worlds: a flat, open world's real max hit elevation is a few
        degrees (so its images crop out the permanently-empty upper
        FOV), while a world with real nearby structure (e.g.
        `arch2025`'s rock formation, hit up to ~52 degrees near the end
        of its path) keeps enough of the FOV to cover it instead of
        silently clipping real signal - a fixed global crop got this
        wrong for `arch2025` specifically (measured 51.8 degrees against
        a hardcoded 15-degree default). `cast_terrain_scan`'s own
        default stays the full sensor spec; only this dataset narrows
        it, and only by what the requested worlds actually need.

        Each index's generated sample is cached in memory after its
        first access - the output is a deterministic function of
        `(world, pose, width, height, v_fov, base_seed + index)`, so
        repeated access to the same index (every training epoch hits
        the same indices, just reshuffled) would otherwise re-run the
        same ray-casting from scratch every single epoch.
        """
        self.width = width
        self.height = height
        self.base_seed = base_seed
        self._sample_cache: dict[int, torch.Tensor] = {}

        self._meshes = {}
        self._flat_index: list[tuple[str, tuple[float, float, float, float]]] = []
        for world in tqdm.tqdm(worlds, desc="Worlds"):
            mesh = load_terrain_mesh(world, gazebo_simulation_root)
            self._meshes[world] = mesh
            path = generate_rover_path(
                world, mesh, step=step, gazebo_simulation_root=gazebo_simulation_root
            )
            self._flat_index.extend((world, pose) for pose in path)

        self.v_fov = (
            v_fov if v_fov is not None else self._auto_compute_v_fov(v_fov_margin_deg)
        )

    def _auto_compute_v_fov(self, margin_deg: float) -> tuple[float, float]:
        max_elevation_deg = LIVOX_MID360_V_FOV[0]
        for world, pose in tqdm.tqdm(self._flat_index, desc="Determining minimum effective vertical FOV"):
            mesh = self._meshes[world]
            points = cast_terrain_scan(
                mesh,
                pose,
                self.width,
                self.height,
                h_fov=LIVOX_MID360_H_FOV,
                v_fov=LIVOX_MID360_V_FOV,
                noise_sigma=0.0,
                outlier_fraction=0.0,
                seed=0,
            )
            if len(points) == 0:
                continue
            elevation_deg = np.degrees(np.arcsin(points[:, 2] / np.linalg.norm(points, axis=1)))
            max_elevation_deg = max(max_elevation_deg, float(elevation_deg.max()))

        upper = min(max_elevation_deg + margin_deg, LIVOX_MID360_V_FOV[1])
        return (LIVOX_MID360_V_FOV[0], upper)

    def __len__(self) -> int:
        return len(self._flat_index)

    def __getitem__(self, index: int) -> torch.Tensor:
        cached = self._sample_cache.get(index)
        if cached is not None:
            return cached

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

        sample = torch.from_numpy(image).permute(2, 0, 1).contiguous().float()
        self._sample_cache[index] = sample
        return sample
