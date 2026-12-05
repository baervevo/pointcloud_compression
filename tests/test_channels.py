import numpy as np
import pytest

from rangeimage.channels import build_multichannel_image, occupancy_channel
from rangeimage.projection import DEFAULT_H_FOV, DEFAULT_V_FOV, project_to_range_image
from rangeimage.geometry import azimuth_elevation_for_pixel

WIDTH, HEIGHT = 36, 16


def _point_at_pixel(row, col, range_val):
    az, el = azimuth_elevation_for_pixel(
        np.array([row]), np.array([col]), WIDTH, HEIGHT, DEFAULT_H_FOV, DEFAULT_V_FOV
    )
    az_r, el_r = np.radians(az[0]), np.radians(el[0])
    return [
        range_val * np.cos(el_r) * np.cos(az_r),
        range_val * np.cos(el_r) * np.sin(az_r),
        range_val * np.sin(el_r),
    ]


def test_occupancy_channel_marks_filled_and_empty_pixels():
    image, counts = project_to_range_image(
        np.array([_point_at_pixel(5, 10, 12.0)]), WIDTH, HEIGHT, return_counts=True
    )
    occ = occupancy_channel(image, counts)
    assert occ[5, 10] == 1.0
    assert occ[0, 0] == 0.0
    assert occ.dtype == np.float64


def test_build_multichannel_image_default_shape_and_values():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(points, WIDTH, HEIGHT)
    assert tensor.shape == (HEIGHT, WIDTH, 2)
    assert np.isclose(tensor[5, 10, 0], 12.0)
    assert tensor[5, 10, 1] == 1.0
    assert tensor[0, 0, 1] == 0.0


def test_build_multichannel_image_respects_requested_channel_order():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(points, WIDTH, HEIGHT, channels=("occupancy", "range"))
    assert tensor[5, 10, 0] == 1.0
    assert np.isclose(tensor[5, 10, 1], 12.0)


def test_build_multichannel_image_single_channel_stays_3d():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(points, WIDTH, HEIGHT, channels=("occupancy",))
    assert tensor.shape == (HEIGHT, WIDTH, 1)
    assert tensor[5, 10, 0] == 1.0


def test_build_multichannel_image_empty_points_all_unoccupied():
    tensor = build_multichannel_image(np.zeros((0, 3)), WIDTH, HEIGHT)
    assert tensor.shape == (HEIGHT, WIDTH, 2)
    assert np.all(tensor[:, :, 1] == 0.0)
    assert np.all(np.isnan(tensor[:, :, 0]))


def test_build_multichannel_image_rejects_unknown_channel():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    with pytest.raises(ValueError, match="nonsense"):
        build_multichannel_image(points, WIDTH, HEIGHT, channels=("nonsense",))
