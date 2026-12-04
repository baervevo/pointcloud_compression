"""Angular <-> pixel mapping for a range image.

A range image is a (height, width) grid indexed by (row, col) where:
- columns span the horizontal field of view (azimuth), wrapping at the
  boundary so the sensor's full 360-degree sweep tiles without a seam.
- rows span the vertical field of view (elevation), with row 0 at the
  top (maximum elevation) and the last row at the bottom (minimum
  elevation), matching normal image display orientation.

All angles are in degrees.
"""

from __future__ import annotations

import numpy as np


def pixel_for_azimuth_elevation(
    azimuth_deg: np.ndarray,
    elevation_deg: np.ndarray,
    width: int,
    height: int,
    h_fov: tuple[float, float],
    v_fov: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map azimuth/elevation arrays to (row, col, valid) pixel indices.

    Azimuth wraps into the half-open interval [h_min, h_max) (the upper
    bound is identified with the lower bound), so it is always valid.
    Elevation outside [v_min, v_max] is marked invalid; row/col for those
    entries are clipped but meaningless.
    """
    h_min, h_max = h_fov
    v_min, v_max = v_fov
    h_span = h_max - h_min
    v_span = v_max - v_min

    azimuth_deg = np.asarray(azimuth_deg, dtype=float)
    elevation_deg = np.asarray(elevation_deg, dtype=float)

    az_wrapped = np.mod(azimuth_deg - h_min, h_span) + h_min
    col = np.floor((az_wrapped - h_min) / h_span * width).astype(np.int64)
    col = np.clip(col, 0, width - 1)

    valid = (elevation_deg >= v_min) & (elevation_deg <= v_max)
    el_clipped = np.clip(elevation_deg, v_min, v_max)
    row = np.floor((v_max - el_clipped) / v_span * height).astype(np.int64)
    row = np.clip(row, 0, height - 1)

    return row, col, valid


def azimuth_elevation_for_pixel(
    row: np.ndarray,
    col: np.ndarray,
    width: int,
    height: int,
    h_fov: tuple[float, float],
    v_fov: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Bin-center azimuth/elevation (degrees) for integer pixel indices."""
    h_min, h_max = h_fov
    v_min, v_max = v_fov
    h_span = h_max - h_min
    v_span = v_max - v_min

    row = np.asarray(row, dtype=float)
    col = np.asarray(col, dtype=float)

    azimuth_deg = h_min + (col + 0.5) / width * h_span
    elevation_deg = v_max - (row + 0.5) / height * v_span
    return azimuth_deg, elevation_deg
