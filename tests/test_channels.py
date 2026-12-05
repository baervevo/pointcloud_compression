import numpy as np
import pytest

from rangeimage.channels import build_multichannel_image, normals_channel, occupancy_channel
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
    occ = occupancy_channel(image, counts, DEFAULT_H_FOV, DEFAULT_V_FOV)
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


def _wall_range_image(width, height, wall_x, h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV):
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    az, el = azimuth_elevation_for_pixel(rows, cols, width, height, h_fov, v_fov)
    az_r, el_r = np.radians(az), np.radians(el)
    cos_az_el = np.cos(el_r) * np.cos(az_r)
    image = np.full((height, width), np.nan)
    facing = cos_az_el > 0.3
    image[facing] = wall_x / cos_az_el[facing]
    image[image > 50.0] = np.nan
    return image


def _floor_range_image(width, height, floor_z, h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV):
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    az, el = azimuth_elevation_for_pixel(rows, cols, width, height, h_fov, v_fov)
    sin_el = np.sin(np.radians(el))
    image = np.full((height, width), np.nan)
    facing = sin_el < -0.1
    image[facing] = floor_z / sin_el[facing]
    image[image > 50.0] = np.nan
    return image


def test_normals_channel_matches_known_flat_wall_normal():
    width, height = 72, 16
    image = _wall_range_image(width, height, wall_x=10.0)
    normals = normals_channel(image, np.zeros_like(image), DEFAULT_H_FOV, DEFAULT_V_FOV)
    assert normals.shape == (height, width, 3)
    valid = ~np.isnan(normals).any(axis=-1)
    assert valid.sum() > 100
    assert np.allclose(normals[valid], [-1.0, 0.0, 0.0], atol=1e-6)


def test_normals_channel_matches_known_floor_normal():
    width, height = 72, 16
    image = _floor_range_image(width, height, floor_z=-1.8)
    normals = normals_channel(image, np.zeros_like(image), DEFAULT_H_FOV, DEFAULT_V_FOV)
    valid = ~np.isnan(normals).any(axis=-1)
    assert valid.sum() > 100
    assert np.allclose(normals[valid], [0.0, 0.0, 1.0], atol=1e-6)


def test_normals_channel_is_nan_where_a_neighbor_is_missing():
    width, height = 72, 16
    image = _wall_range_image(width, height, wall_x=10.0)
    row, col = 8, 40
    assert not np.isnan(image[row, col])
    broken = image.copy()
    broken[row, col + 1] = np.nan
    normals = normals_channel(broken, np.zeros_like(broken), DEFAULT_H_FOV, DEFAULT_V_FOV)
    assert np.isnan(normals[row, col]).all()


def test_normals_channel_wraps_azimuth_across_the_360_degree_seam():
    # A wall behind the sensor (facing -x) is visible near azimuth
    # +-180 degrees - columns 0 and width-1, the one place a circular
    # and a non-circular horizontal-tangent stencil disagree.
    width, height = 72, 16
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    az, el = azimuth_elevation_for_pixel(rows, cols, width, height, DEFAULT_H_FOV, DEFAULT_V_FOV)
    az_r, el_r = np.radians(az), np.radians(el)
    cos_az_el = np.cos(el_r) * np.cos(az_r)
    image = np.full((height, width), np.nan)
    facing = cos_az_el < -0.3
    image[facing] = -10.0 / cos_az_el[facing]
    image[image > 50.0] = np.nan
    assert not np.isnan(image[:, 0]).all()  # sanity: the seam columns do have data
    assert not np.isnan(image[:, width - 1]).all()

    normals = normals_channel(image, np.zeros_like(image), DEFAULT_H_FOV, DEFAULT_V_FOV)
    valid = ~np.isnan(normals).any(axis=-1)
    assert valid[:, 0].any() and valid[:, width - 1].any()
    assert np.allclose(normals[valid], [1.0, 0.0, 0.0], atol=1e-6)


def test_build_multichannel_image_can_include_normals():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(
        points, WIDTH, HEIGHT, channels=("range", "occupancy", "normals")
    )
    assert tensor.shape == (HEIGHT, WIDTH, 5)
