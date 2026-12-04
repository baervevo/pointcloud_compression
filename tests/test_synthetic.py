import itertools

import numpy as np

from rangeimage.synthetic import ROOM_MAX, ROOM_MIN, generate_synthetic_scene

WIDTH = 36
HEIGHT = 16
OVERSAMPLE = 2


def test_shape_matches_oversampled_grid():
    # max_range=1000 keeps every far-corner ray in range, isolating this
    # test to pure grid-shape/finiteness, independent of range-dropout.
    points = generate_synthetic_scene(
        WIDTH,
        HEIGHT,
        oversample=OVERSAMPLE,
        noise_sigma=0.0,
        outlier_fraction=0.0,
        max_range=1000.0,
        seed=1,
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


def test_rays_beyond_max_range_are_dropped():
    # A sensor has a maximum range: beams whose first surface is farther
    # than that get no return at all, not a far-away point. The default
    # room has corners beyond 11m from the origin, so a 5m max_range must
    # drop some of the oversampled grid's rays entirely.
    points = generate_synthetic_scene(
        WIDTH,
        HEIGHT,
        oversample=OVERSAMPLE,
        noise_sigma=0.0,
        outlier_fraction=0.0,
        max_range=5.0,
        seed=5,
    )
    full_grid_size = WIDTH * OVERSAMPLE * HEIGHT * OVERSAMPLE
    assert 0 < points.shape[0] < full_grid_size
    ranges = np.linalg.norm(points, axis=1)
    assert np.all(ranges <= 5.0 + 1e-6)


def test_default_max_range_leaves_some_pixels_empty_in_far_corners():
    # Integration check for the plan's anti-goal ("empty pixels...
    # visible, not papered over"): with the demo's default max_range,
    # full 360-degree azimuth coverage, and a clean (noise-free,
    # outlier-free) scene, the far corners of the room exceed max_range
    # and must show up as genuinely empty (NaN) pixels in the projected
    # range image.
    from rangeimage.projection import project_to_range_image

    width, height = 180, 64
    points = generate_synthetic_scene(
        width, height, oversample=4, noise_sigma=0.0, outlier_fraction=0.0, seed=0
    )
    image = project_to_range_image(points, width, height)
    assert np.isnan(image).any()
