import itertools

import numpy as np

from rangeimage.synthetic import ROOM_MAX, ROOM_MIN, generate_synthetic_scene

WIDTH = 36
HEIGHT = 16
OVERSAMPLE = 2


def test_shape_matches_oversampled_grid():
    points = generate_synthetic_scene(
        WIDTH, HEIGHT, oversample=OVERSAMPLE, noise_sigma=0.0, outlier_fraction=0.0, seed=1
    )
    assert points.shape == (WIDTH * OVERSAMPLE * HEIGHT * OVERSAMPLE, 3)
    assert np.all(np.isfinite(points))


def test_reproducible_with_same_seed():
    a = generate_synthetic_scene(WIDTH, HEIGHT, oversample=OVERSAMPLE, seed=42)
    b = generate_synthetic_scene(WIDTH, HEIGHT, oversample=OVERSAMPLE, seed=42)
    assert np.array_equal(a, b)


def test_different_seeds_differ():
    a = generate_synthetic_scene(WIDTH, HEIGHT, oversample=OVERSAMPLE, seed=1)
    b = generate_synthetic_scene(WIDTH, HEIGHT, oversample=OVERSAMPLE, seed=2)
    assert not np.array_equal(a, b)


def test_clean_points_stay_within_room_bounds():
    points = generate_synthetic_scene(
        WIDTH, HEIGHT, oversample=OVERSAMPLE, noise_sigma=0.0, outlier_fraction=0.0, seed=7
    )
    tol = 1e-6
    assert np.all(points[:, 0] >= ROOM_MIN[0] - tol) and np.all(points[:, 0] <= ROOM_MAX[0] + tol)
    assert np.all(points[:, 1] >= ROOM_MIN[1] - tol) and np.all(points[:, 1] <= ROOM_MAX[1] + tol)
    assert np.all(points[:, 2] >= ROOM_MIN[2] - tol) and np.all(points[:, 2] <= ROOM_MAX[2] + tol)


def test_all_outliers_land_outside_normal_range_band():
    # With every sample forced to be an outlier, every range is either a
    # close short-range return or a far long-range return, never a
    # plausible in-room distance.
    points = generate_synthetic_scene(
        WIDTH, HEIGHT, oversample=OVERSAMPLE, noise_sigma=0.0, outlier_fraction=1.0, seed=3
    )
    ranges = np.linalg.norm(points, axis=1)
    # Farthest a real (non-outlier) room surface can be from the sensor
    # at the origin: the room corner furthest from it.
    corners = itertools.product(*zip(ROOM_MIN, ROOM_MAX))
    max_room_distance = max(np.linalg.norm(corner) for corner in corners)
    assert np.all((ranges < 1.0) | (ranges > max_room_distance))
