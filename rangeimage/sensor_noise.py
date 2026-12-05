"""Sensor artifacts shared by every ray-casting scene source: Gaussian
range noise, long/short-range outlier returns, and a sensor max-range
cutoff. Extracted from `rangeimage.synthetic` so the real-terrain
scanner (`rangeimage.terrain`) behaves identically to the synthetic
room once rays have been cast, rather than re-implementing the same
noise model twice.
"""

from __future__ import annotations

import numpy as np

SHORT_OUTLIER_RANGE = (0.3, 1.0)
LONG_OUTLIER_RANGE = (15.0, 30.0)
MIN_RANGE = 0.05


def apply_sensor_noise(
    clean_distances: np.ndarray,
    directions: np.ndarray,
    rng: np.random.Generator,
    noise_sigma: float,
    outlier_fraction: float,
    max_range: float,
    short_outlier_range: tuple[float, float] = SHORT_OUTLIER_RANGE,
    long_outlier_range: tuple[float, float] = LONG_OUTLIER_RANGE,
    min_range: float = MIN_RANGE,
) -> np.ndarray:
    """Apply noise/outliers/max-range dropout, returning sensor-relative XYZ.

    `clean_distances` are the true ray-cast distances; rays whose clean
    distance exceeds `max_range` are dropped entirely (a real sensor
    max-range cutoff, not clamped to a far-away point). The remainder
    get Gaussian range noise, then a random `outlier_fraction` of all
    samples (including ones that will be dropped - the drop decision is
    based on the *clean* distance alone, so outlier injection never
    rescues an out-of-range sample) are replaced by a long- or
    short-range outlier value.
    """
    n = len(clean_distances)
    in_range = clean_distances <= max_range

    distances = clean_distances
    if noise_sigma > 0:
        distances = distances + rng.normal(0.0, noise_sigma, size=n)
    distances = np.clip(distances, min_range, None)

    n_outliers = int(round(outlier_fraction * n))
    if n_outliers > 0:
        outlier_idx = rng.choice(n, size=n_outliers, replace=False)
        is_long = rng.random(n_outliers) < 0.5
        long_vals = rng.uniform(*long_outlier_range, size=n_outliers)
        short_vals = rng.uniform(*short_outlier_range, size=n_outliers)
        distances[outlier_idx] = np.where(is_long, long_vals, short_vals)

    points = distances[:, None] * directions
    return points[in_range]
