"""Vectorized ray intersection primitives for synthetic scene ray-casting.

All rays originate at the sensor origin (0, 0, 0); only a direction array
is needed. Distances (`t`) are in the same units as the scene (meters).
"""

from __future__ import annotations

import numpy as np


def intersect_ray_box(
    directions: np.ndarray, box_min: np.ndarray, box_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slab-method ray/axis-aligned-box intersection, rays from the origin.

    Returns (t_near, t_far, hit). `hit` is True where the ray's segment
    [t_near, t_far] is non-empty and does not lie entirely behind the
    origin (t_far >= max(t_near, 0)). Works whether the origin is inside
    the box (t_near < 0 <= t_far) or outside it (0 <= t_near <= t_far).
    """
    directions = np.asarray(directions, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = 1.0 / directions
        t0 = box_min * inv_d
        t1 = box_max * inv_d
    # A ray with a zero direction component on an axis where a box bound
    # is exactly zero computes 0 * inf -> NaN. That axis is then actually
    # unconstrained: the position on it never moves, and it is exactly on
    # the (boundary-inclusive) box bound that produced the NaN, so it is
    # always within the slab. Treat it as imposing no limit.
    unconstrained = np.isnan(t0) | np.isnan(t1)
    if np.any(unconstrained):
        t0 = np.where(unconstrained, -np.inf, t0)
        t1 = np.where(unconstrained, np.inf, t1)
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_near = np.max(tmin, axis=1)
    t_far = np.min(tmax, axis=1)
    hit = t_far >= np.maximum(t_near, 0.0)
    return t_near, t_far, hit


def intersect_ray_cylinder(
    directions: np.ndarray,
    center_xy: tuple[float, float],
    radius: float,
    z_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest positive intersection with a finite vertical cylinder.

    The cylinder's lateral surface only (no top/bottom caps): a ray whose
    z leaves `z_range` before crossing the lateral surface misses. Rays
    from the origin, which is assumed outside the cylinder.
    """
    directions = np.asarray(directions, dtype=float)
    dx, dy, dz = directions[:, 0], directions[:, 1], directions[:, 2]
    cx, cy = center_xy
    ox, oy = -cx, -cy

    a = dx**2 + dy**2
    b = 2.0 * (ox * dx + oy * dy)
    c = ox**2 + oy**2 - radius**2

    hit = np.zeros(len(directions), dtype=bool)
    t = np.full(len(directions), np.inf, dtype=float)

    nonparallel = a > 1e-12
    disc = np.full(len(directions), -1.0, dtype=float)
    disc[nonparallel] = b[nonparallel] ** 2 - 4 * a[nonparallel] * c
    has_real_roots = nonparallel & (disc >= 0)

    sqrt_disc = np.zeros(len(directions), dtype=float)
    sqrt_disc[has_real_roots] = np.sqrt(disc[has_real_roots])

    t_candidates = np.full((len(directions), 2), np.inf, dtype=float)
    idx = np.flatnonzero(has_real_roots)
    t_candidates[idx, 0] = (-b[idx] - sqrt_disc[idx]) / (2 * a[idx])
    t_candidates[idx, 1] = (-b[idx] + sqrt_disc[idx]) / (2 * a[idx])

    for root_idx in (0, 1):
        tc = t_candidates[:, root_idx]
        z_at_t = np.zeros(len(directions), dtype=float)
        z_at_t[has_real_roots] = tc[has_real_roots] * dz[has_real_roots]
        valid = (
            has_real_roots
            & (tc > 1e-9)
            & (z_at_t >= z_range[0])
            & (z_at_t <= z_range[1])
            & (tc < t)
        )
        t = np.where(valid, tc, t)
        hit = hit | valid

    return t, hit
