"""Inverse transform: range image -> 3D points, for visualizing round-trip loss.

Each non-NaN pixel becomes one point, placed at its pixel's bin-center
azimuth/elevation and its stored (post-rejection) median range. This is
the reconstruction side of the lossy projection: comparing it against the
original point cloud is what makes the compression's lossiness visible.
"""

from __future__ import annotations

import numpy as np

from rangeimage.geometry import azimuth_elevation_for_pixel
from rangeimage.projection import DEFAULT_H_FOV, DEFAULT_V_FOV


def reconstruct_vertex_map(
    range_image: np.ndarray,
    width: int,
    height: int,
    h_fov: tuple[float, float] = DEFAULT_H_FOV,
    v_fov: tuple[float, float] = DEFAULT_V_FOV,
) -> np.ndarray:
    """Convert every pixel of a (height, width) range image to XYZ.

    Returns a dense `(height, width, 3)` array - every pixel gets a row,
    using its bin-center azimuth/elevation and its stored range; a NaN
    range image pixel gives a NaN XYZ row. Unlike `reconstruct_point_cloud`,
    nothing is filtered out, so this is the basis for any channel (e.g.
    gradient-based normals) that needs to compare a pixel to its
    neighbors on the same dense grid.
    """
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    azimuth_deg, elevation_deg = azimuth_elevation_for_pixel(
        rows, cols, width, height, h_fov, v_fov
    )
    az_r = np.radians(azimuth_deg)
    el_r = np.radians(elevation_deg)

    x = range_image * np.cos(el_r) * np.cos(az_r)
    y = range_image * np.cos(el_r) * np.sin(az_r)
    z = range_image * np.sin(el_r)

    return np.stack([x, y, z], axis=-1)


def reconstruct_point_cloud(
    range_image: np.ndarray,
    width: int,
    height: int,
    h_fov: tuple[float, float] = DEFAULT_H_FOV,
    v_fov: tuple[float, float] = DEFAULT_V_FOV,
) -> np.ndarray:
    """Convert a (height, width) range image back to an (M, 3) point cloud.

    NaN (empty) pixels are skipped; the output has one row per non-NaN
    pixel.
    """
    vertex_map = reconstruct_vertex_map(range_image, width, height, h_fov, v_fov)
    return vertex_map[~np.isnan(range_image)]
