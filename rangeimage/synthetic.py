"""Synthetic LiDAR-like scene: a small room with a few boxes and
cylinders, sampled by ray-casting from the sensor origin.

The sampling grid is oversampled relative to the eventual range-image
resolution (`oversample` times denser in both azimuth and elevation), so
each output pixel typically receives several raw candidate points -
giving the projection's per-pixel median/outlier-rejection step actual
work to do. Each ray gets a small angular jitter, Gaussian range noise,
and a chance of being replaced by a long- or short-range outlier return,
emulating real sensor artifacts (flying pixels, retro-reflections).
"""

from __future__ import annotations

import numpy as np

from rangeimage.geometry import azimuth_elevation_for_pixel
from rangeimage.projection import DEFAULT_H_FOV, DEFAULT_V_FOV
from rangeimage.scene_geometry import intersect_ray_box, intersect_ray_cylinder

# Default room: floor/ceiling/walls as one axis-aligned box, sensor at
# the origin, well inside it.
ROOM_MIN = (-8.0, -8.0, -1.8)
ROOM_MAX = (8.0, 8.0, 1.5)

# A few boxes at different distances/heights (box_min, box_max), all
# inside the room and clear of the origin.
BOXES = (
    ((2.0, 2.0, -1.8), (3.5, 4.0, -0.2)),
    ((-5.0, -6.0, -1.8), (-3.0, -4.0, 0.8)),
)

# A few cylinders (center_xy, radius, z_range), likewise inside the room
# and clear of the origin.
CYLINDERS = (
    ((5.0, -3.0), 0.6, (-1.8, 0.3)),
    ((-2.0, 5.5), 0.9, (-1.8, 1.2)),
)

_SHORT_OUTLIER_RANGE = (0.3, 1.0)
_LONG_OUTLIER_RANGE = (15.0, 30.0)
_MIN_RANGE = 0.05
# Beyond this, a beam that would otherwise exit through a room wall
# instead gets no return at all (real sensors have a finite max range).
# The default room's far corners (~11.5m from the origin) exceed it, so
# the demo's default scene genuinely has empty pixels in those
# directions instead of only ever reporting a value.
_DEFAULT_MAX_RANGE = 10.0


def _cast_rays(directions: np.ndarray) -> np.ndarray:
    """Nearest scene-surface distance along each (unit) ray direction."""
    best = np.full(len(directions), np.inf, dtype=float)

    _, t_far, hit = intersect_ray_box(directions, np.array(ROOM_MIN), np.array(ROOM_MAX))
    best = np.where(hit, np.minimum(best, t_far), best)

    for box_min, box_max in BOXES:
        t_near, _, hit = intersect_ray_box(directions, np.array(box_min), np.array(box_max))
        candidate = np.where(hit & (t_near > 1e-6), t_near, np.inf)
        best = np.minimum(best, candidate)

    for center_xy, radius, z_range in CYLINDERS:
        t, hit = intersect_ray_cylinder(directions, center_xy, radius, z_range)
        candidate = np.where(hit, t, np.inf)
        best = np.minimum(best, candidate)

    return best


def generate_synthetic_scene(
    width: int,
    height: int,
    h_fov: tuple[float, float] = DEFAULT_H_FOV,
    v_fov: tuple[float, float] = DEFAULT_V_FOV,
    oversample: int = 4,
    noise_sigma: float = 0.02,
    outlier_fraction: float = 0.03,
    jitter_frac: float = 0.5,
    max_range: float = _DEFAULT_MAX_RANGE,
    seed: int | None = None,
) -> np.ndarray:
    """Ray-cast a synthetic room scene on an oversampled angular grid.

    Returns an (M, 3) array of XYZ points relative to the sensor, where
    M <= (width * oversample) * (height * oversample): rays whose first
    clean scene surface is farther than `max_range` get no return at all
    (dropped, not clamped), matching a real sensor's maximum range and
    giving genuinely empty pixels after projection - not every direction
    reports a value.
    """
    rng = np.random.default_rng(seed)

    width_os = width * oversample
    height_os = height * oversample
    row_grid, col_grid = np.meshgrid(
        np.arange(height_os), np.arange(width_os), indexing="ij"
    )
    rows = row_grid.ravel()
    cols = col_grid.ravel()

    azimuth_deg, elevation_deg = azimuth_elevation_for_pixel(
        rows, cols, width_os, height_os, h_fov, v_fov
    )

    h_bin = (h_fov[1] - h_fov[0]) / width_os
    v_bin = (v_fov[1] - v_fov[0]) / height_os
    n = azimuth_deg.shape[0]
    azimuth_deg = azimuth_deg + rng.uniform(-0.5, 0.5, size=n) * jitter_frac * h_bin
    elevation_deg = elevation_deg + rng.uniform(-0.5, 0.5, size=n) * jitter_frac * v_bin
    elevation_deg = np.clip(elevation_deg, v_fov[0], v_fov[1])

    az_r = np.radians(azimuth_deg)
    el_r = np.radians(elevation_deg)
    directions = np.stack(
        [
            np.cos(el_r) * np.cos(az_r),
            np.cos(el_r) * np.sin(az_r),
            np.sin(el_r),
        ],
        axis=1,
    )

    clean_distances = _cast_rays(directions)
    in_range = clean_distances <= max_range

    distances = clean_distances
    if noise_sigma > 0:
        distances = distances + rng.normal(0.0, noise_sigma, size=n)
    distances = np.clip(distances, _MIN_RANGE, None)

    n_outliers = int(round(outlier_fraction * n))
    if n_outliers > 0:
        outlier_idx = rng.choice(n, size=n_outliers, replace=False)
        is_long = rng.random(n_outliers) < 0.5
        long_vals = rng.uniform(*_LONG_OUTLIER_RANGE, size=n_outliers)
        short_vals = rng.uniform(*_SHORT_OUTLIER_RANGE, size=n_outliers)
        distances[outlier_idx] = np.where(is_long, long_vals, short_vals)

    points = distances[:, None] * directions
    return points[in_range]
