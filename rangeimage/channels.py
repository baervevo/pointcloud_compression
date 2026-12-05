"""Multichannel image-space tensor built on top of the range image.

A channel is a plain function `(range_image, counts, h_fov, v_fov) ->
ndarray`, operating only on `project_to_range_image`'s existing outputs
(no per-point access, no re-projection) - the ndarray is `(H, W)` for a
scalar channel (range, occupancy) or `(H, W, k)` for a k-component
vector channel (normals). This keeps adding a channel a localized
change: write one function with this signature and register it,
without touching `project_to_range_image` or any other channel.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from rangeimage.projection import (
    DEFAULT_H_FOV,
    DEFAULT_V_FOV,
    project_to_range_image,
)
from rangeimage.reconstruction import reconstruct_vertex_map

_RANGE_CHANNEL = "range"


def occupancy_channel(
    range_image: np.ndarray,
    counts: np.ndarray,
    h_fov: tuple[float, float],
    v_fov: tuple[float, float],
) -> np.ndarray:
    """1.0 where a pixel got a reported value, 0.0 where it's empty (NaN).

    `counts`, `h_fov`, `v_fov` are accepted but unused here, so every
    channel - including the geometry-aware normals one - shares one
    call shape.
    """
    return (~np.isnan(range_image)).astype(np.float64)


def normals_channel(
    range_image: np.ndarray,
    counts: np.ndarray,
    h_fov: tuple[float, float],
    v_fov: tuple[float, float],
) -> np.ndarray:
    """Per-pixel unit surface normal, estimated from depth gradients.

    Builds the dense per-pixel 3D position ("vertex map"), takes a
    central difference across columns (circular - azimuth wraps at the
    seam, same as everywhere else in this codebase) for the horizontal
    tangent and a central difference across rows (one-sided at the
    first/last row - elevation does not wrap) for the vertical tangent,
    and returns the normalized cross product, oriented to face back
    toward the sensor. NaN wherever the pixel or either neighbor used in
    its tangent is NaN (an unreliable/undefined normal, left visibly
    missing rather than guessed at).
    """
    height, width = range_image.shape
    vertices = reconstruct_vertex_map(range_image, width, height, h_fov, v_fov)

    du = np.roll(vertices, -1, axis=1) - np.roll(vertices, 1, axis=1)
    dv = np.empty_like(vertices)
    dv[1:-1] = vertices[2:] - vertices[:-2]
    dv[0] = vertices[1] - vertices[0]
    dv[-1] = vertices[-1] - vertices[-2]

    normal = np.cross(du, dv)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        normal = normal / norm

    facing_away = np.sum(normal * vertices, axis=-1, keepdims=True) > 0
    return np.where(facing_away, -normal, normal)


# Name -> channel function. "range" is not here: it *is* the array every
# other channel is computed from, so build_multichannel_image handles it
# as a pass-through instead of a registry lookup.
CHANNELS: dict[
    str, Callable[[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]], np.ndarray]
] = {
    "occupancy": occupancy_channel,
    "normals": normals_channel,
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

    Returns a `(height, width, C)` float array (`C` is the total number
    of components across every requested channel - 1 each for range and
    occupancy, 3 for normals); the components of `channels[i]` always
    appear before `channels[i+1]`'s, in the order `channels` was given.
    """
    range_image, counts = project_to_range_image(
        points, width, height, h_fov, v_fov, k, return_counts=True
    )

    layers = []
    for name in channels:
        if name == _RANGE_CHANNEL:
            layer = range_image
        elif name in CHANNELS:
            layer = CHANNELS[name](range_image, counts, h_fov, v_fov)
        else:
            raise ValueError(f"unknown channel: {name!r}")

        if layer.ndim == 2:
            layer = layer[..., None]
        layers.append(layer)

    return np.concatenate(layers, axis=-1)
