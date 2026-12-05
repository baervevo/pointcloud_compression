"""Multichannel image-space tensor built on top of the range image.

A channel is a plain function `(range_image, counts) -> (H, W) ndarray`,
operating only on `project_to_range_image`'s existing outputs - no
per-point access, no re-projection. This keeps adding a channel (the
next candidate: surface normals estimated from depth gradients between
neighboring pixels) a localized change: write one function with this
signature and register it, without touching `project_to_range_image` or
any other channel.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from rangeimage.projection import (
    DEFAULT_H_FOV,
    DEFAULT_V_FOV,
    project_to_range_image,
)

_RANGE_CHANNEL = "range"


def occupancy_channel(range_image: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """1.0 where a pixel got a reported value, 0.0 where it's empty (NaN).

    `counts` is accepted but unused here, so every channel - including a
    future depth-gradient normals one, which will want neighboring
    `range_image` values - shares one call shape.
    """
    return (~np.isnan(range_image)).astype(np.float64)


# Name -> channel function. "range" is not here: it *is* the array every
# other channel is computed from, so build_multichannel_image handles it
# as a pass-through instead of a registry lookup.
CHANNELS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "occupancy": occupancy_channel,
}


def build_multichannel_image(
    points: np.ndarray,
    width: int,
    height: int,
    h_fov: tuple[float, float] = DEFAULT_H_FOV,
    v_fov: tuple[float, float] = DEFAULT_V_FOV,
    k: float | None = 3.5,
    channels: tuple[str, ...] = (_RANGE_CHANNEL, "occupancy"),
) -> np.ndarray:
    """Project once, then stack the requested channels into one tensor.

    Returns a `(height, width, len(channels))` float array; channel `c`
    in the output is always `channels[c]`, in the order given.
    """
    range_image, counts = project_to_range_image(
        points, width, height, h_fov, v_fov, k, return_counts=True
    )

    layers = []
    for name in channels:
        if name == _RANGE_CHANNEL:
            layers.append(range_image)
        elif name in CHANNELS:
            layers.append(CHANNELS[name](range_image, counts))
        else:
            raise ValueError(f"unknown channel: {name!r}")

    return np.stack(layers, axis=-1)
