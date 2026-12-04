import numpy as np

from rangeimage.geometry import azimuth_elevation_for_pixel, pixel_for_azimuth_elevation

H_FOV = (-180.0, 180.0)
V_FOV = (-24.8, 2.0)
WIDTH = 360
HEIGHT = 64


def test_pixel_for_azimuth_elevation_center_of_grid():
    # azimuth 0 is the midpoint of the h_fov range -> middle column.
    row, col, valid = pixel_for_azimuth_elevation(
        np.array([0.0]), np.array([-11.4]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    assert valid[0]
    assert col[0] == WIDTH // 2
    assert 0 <= row[0] < HEIGHT


def test_pixel_for_azimuth_elevation_top_and_bottom_rows():
    # max elevation -> row 0 (top); min elevation -> last row (bottom).
    row_top, _, valid_top = pixel_for_azimuth_elevation(
        np.array([0.0]), np.array([V_FOV[1] - 1e-6]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    row_bottom, _, valid_bottom = pixel_for_azimuth_elevation(
        np.array([0.0]), np.array([V_FOV[0] + 1e-6]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    assert valid_top[0] and valid_bottom[0]
    assert row_top[0] == 0
    assert row_bottom[0] == HEIGHT - 1


def test_pixel_for_azimuth_elevation_wraps_at_boundary():
    # azimuth exactly at the upper h_fov bound wraps to column 0, matching -180.
    row_pos, col_pos, valid_pos = pixel_for_azimuth_elevation(
        np.array([180.0]), np.array([0.0]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    row_neg, col_neg, valid_neg = pixel_for_azimuth_elevation(
        np.array([-180.0]), np.array([0.0]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    assert valid_pos[0] and valid_neg[0]
    assert col_pos[0] == col_neg[0] == 0
    assert row_pos[0] == row_neg[0]


def test_pixel_for_azimuth_elevation_rejects_out_of_vertical_fov():
    row, col, valid = pixel_for_azimuth_elevation(
        np.array([0.0, 0.0]),
        np.array([V_FOV[1] + 5.0, V_FOV[0] - 5.0]),
        WIDTH,
        HEIGHT,
        H_FOV,
        V_FOV,
    )
    assert not valid[0]
    assert not valid[1]


def test_azimuth_elevation_for_pixel_round_trip():
    rows = np.array([0, HEIGHT - 1, HEIGHT // 2])
    cols = np.array([0, WIDTH - 1, WIDTH // 2])
    az, el = azimuth_elevation_for_pixel(rows, cols, WIDTH, HEIGHT, H_FOV, V_FOV)
    row2, col2, valid = pixel_for_azimuth_elevation(az, el, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert valid.all()
    assert np.array_equal(row2, rows)
    assert np.array_equal(col2, cols)
