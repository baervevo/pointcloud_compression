import numpy as np

from rangeimage.geometry import azimuth_elevation_for_pixel
from rangeimage.projection import project_to_range_image

H_FOV = (-180.0, 180.0)
V_FOV = (-24.8, 2.0)
WIDTH = 36
HEIGHT = 16


def _point_at_pixel(row, col, range_val, azimuth_jitter=0.0, elevation_jitter=0.0):
    az, el = azimuth_elevation_for_pixel(
        np.array([row]), np.array([col]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    az = az[0] + azimuth_jitter
    el = el[0] + elevation_jitter
    az_r, el_r = np.radians(az), np.radians(el)
    x = range_val * np.cos(el_r) * np.cos(az_r)
    y = range_val * np.cos(el_r) * np.sin(az_r)
    z = range_val * np.sin(el_r)
    return [x, y, z]


def test_single_point_sets_its_pixel_to_its_range():
    row, col = 5, 10
    point = _point_at_pixel(row, col, range_val=12.0)
    image = project_to_range_image(np.array([point]), WIDTH, HEIGHT, H_FOV, V_FOV)
    assert image.shape == (HEIGHT, WIDTH)
    assert np.isclose(image[row, col], 12.0, atol=1e-6)


def test_empty_pixels_are_nan():
    point = _point_at_pixel(5, 10, range_val=12.0)
    image = project_to_range_image(np.array([point]), WIDTH, HEIGHT, H_FOV, V_FOV)
    assert np.isnan(image[0, 0])


def test_pixel_value_is_median_of_its_points():
    row, col = 5, 10
    points = [
        _point_at_pixel(row, col, 10.0),
        _point_at_pixel(row, col, 11.0),
        _point_at_pixel(row, col, 12.0),
    ]
    image = project_to_range_image(np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV)
    assert np.isclose(image[row, col], 11.0, atol=1e-6)


def test_outlier_rejection_removes_far_outlier_before_median():
    row, col = 5, 10
    # Two inliers that straddle 10.0 (9.0, 11.0) plus one gross outlier.
    # Raw median of [9.0, 11.0, 500.0] is 11.0 (the outlier only shifts
    # which inlier rank becomes the middle element). After MAD rejection
    # drops the outlier, the median of the surviving inliers is 10.0 -
    # a different, provable value, not just "near 10".
    points = [
        _point_at_pixel(row, col, 9.0),
        _point_at_pixel(row, col, 11.0),
        _point_at_pixel(row, col, 500.0),
    ]

    with_rejection = project_to_range_image(
        np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV, k=3.5
    )
    without_rejection = project_to_range_image(
        np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV, k=None
    )

    assert np.isclose(with_rejection[row, col], 10.0, atol=1e-6)
    assert np.isclose(without_rejection[row, col], 11.0, atol=1e-6)


def test_return_counts_reports_points_per_pixel():
    row, col = 5, 10
    points = [_point_at_pixel(row, col, r) for r in (9.0, 10.0, 11.0)]
    image, counts = project_to_range_image(
        np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV, return_counts=True
    )
    assert counts[row, col] == 3
    assert counts[0, 0] == 0


def test_return_counts_reflects_rejected_outliers():
    # Counts report surviving (post-rejection) points, not raw arrivals:
    # this is what actually fed the reported median, and it is what
    # varies meaningfully across the image (unlike the raw oversample
    # arrival count, which is constant by construction).
    row, col = 5, 10
    points = [
        _point_at_pixel(row, col, 9.0),
        _point_at_pixel(row, col, 11.0),
        _point_at_pixel(row, col, 500.0),  # gross outlier, gets rejected
    ]
    _, counts_with = project_to_range_image(
        np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV, k=3.5, return_counts=True
    )
    _, counts_without = project_to_range_image(
        np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV, k=None, return_counts=True
    )
    assert counts_with[row, col] == 2
    assert counts_without[row, col] == 3
