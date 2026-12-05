import numpy as np

from rangeimage.sensor_noise import apply_sensor_noise


def test_apply_sensor_noise_drops_rays_beyond_max_range():
    clean = np.array([5.0, 50.0])
    directions = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rng = np.random.default_rng(0)
    points = apply_sensor_noise(clean, directions, rng, 0.0, 0.0, max_range=10.0)
    assert points.shape == (1, 3)
    assert np.isclose(np.linalg.norm(points[0]), 5.0)


def test_apply_sensor_noise_all_outliers_land_outside_a_normal_band():
    clean = np.full(100, 5.0)
    directions = np.tile([1.0, 0.0, 0.0], (100, 1))
    rng = np.random.default_rng(0)
    points = apply_sensor_noise(clean, directions, rng, 0.0, 1.0, max_range=40.0)
    ranges = np.linalg.norm(points, axis=1)
    assert np.all((ranges < 1.0) | (ranges > 10.0))
