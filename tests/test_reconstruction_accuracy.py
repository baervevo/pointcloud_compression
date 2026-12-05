"""Reconstruction accuracy for predefined (hand-derived, deterministic)
point configurations - no RNG. These quantify how close the full
project -> reconstruct round trip gets to a known-correct answer, as
opposed to tests/test_reconstruction.py's single-pixel wiring checks.
"""

import numpy as np
import pytest

from rangeimage.geometry import azimuth_elevation_for_pixel
from rangeimage.projection import project_to_range_image
from rangeimage.reconstruction import reconstruct_point_cloud

H_FOV = (-180.0, 180.0)
V_FOV = (-24.8, 2.0)
WIDTH = 72
HEIGHT = 16


def _point_at_pixel(row, col, width, height, h_fov, v_fov, range_val):
    """An XYZ point lying exactly on (row, col)'s bin-center direction."""
    az, el = azimuth_elevation_for_pixel(
        np.array([row]), np.array([col]), width, height, h_fov, v_fov
    )
    az_r, el_r = np.radians(az[0]), np.radians(el[0])
    return np.array(
        [
            range_val * np.cos(el_r) * np.cos(az_r),
            range_val * np.cos(el_r) * np.sin(az_r),
            range_val * np.sin(el_r),
        ]
    )


def test_single_known_point_round_trips_to_near_machine_precision():
    # A point placed exactly at a pixel's bin-center direction has zero
    # quantization error: the whole pipeline should recover it almost
    # exactly, not just "close".
    point = _point_at_pixel(5, 30, WIDTH, HEIGHT, H_FOV, V_FOV, range_val=25.0)
    image = project_to_range_image(np.array([point]), WIDTH, HEIGHT, H_FOV, V_FOV)
    reconstructed = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)

    assert reconstructed.shape == (1, 3)
    assert np.allclose(reconstructed[0], point, atol=1e-9)


def test_flat_wall_round_trips_accurately_across_full_field_of_view():
    # A known flat wall at x = WALL_X, built analytically: for every
    # pixel whose bin-center direction actually faces the wall, place
    # exactly one point at the exact distance that direction would hit
    # x = WALL_X. Every one of those pixels should round-trip back to
    # (approximately) x = WALL_X with no systematic bias anywhere across
    # the field of view - a single point test could pass by coincidence
    # (e.g. a sign error that happens to cancel at one angle); sweeping
    # every pixel can't.
    WALL_X = 10.0
    rows, cols = np.meshgrid(np.arange(HEIGHT), np.arange(WIDTH), indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()
    az, el = azimuth_elevation_for_pixel(rows, cols, WIDTH, HEIGHT, H_FOV, V_FOV)
    az_r, el_r = np.radians(az), np.radians(el)
    cos_az_el = np.cos(el_r) * np.cos(az_r)

    # Keep directions that plausibly hit the wall within sensor range;
    # drop near-grazing ones (cos ~ 0) where r would blow up.
    facing = cos_az_el > 0.3
    ranges = WALL_X / cos_az_el[facing]
    in_range = ranges <= 50.0
    ranges = ranges[in_range]
    az_r_f = az_r[facing][in_range]
    el_r_f = el_r[facing][in_range]

    assert ranges.size > 50, "sanity check: the sweep should cover many pixels"

    points = np.stack(
        [
            ranges * np.cos(el_r_f) * np.cos(az_r_f),
            ranges * np.cos(el_r_f) * np.sin(az_r_f),
            ranges * np.sin(el_r_f),
        ],
        axis=1,
    )
    # Every generated point lies exactly on x = WALL_X by construction.
    assert np.allclose(points[:, 0], WALL_X, atol=1e-9)

    image = project_to_range_image(points, WIDTH, HEIGHT, H_FOV, V_FOV)
    reconstructed = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)

    # One point per pixel landed exactly at that pixel's own bin center,
    # so reconstruction (same bin center, same range) must recover each
    # wall point almost exactly - not merely "near the wall".
    assert reconstructed.shape == points.shape
    assert np.max(np.abs(reconstructed[:, 0] - WALL_X)) < 1e-6
    assert np.allclose(np.sort(reconstructed, axis=0), np.sort(points, axis=0), atol=1e-6)


def test_outlier_contaminated_pixel_recovers_known_true_distance():
    # Two inliers that straddle the known true distance (9.0, 11.0 ->
    # true average 10.0) plus one gross outlier, at the same pixel.
    # With 3 samples, the raw median (no rejection) would just be 11.0
    # - the larger inlier, not the averaged true value - so this only
    # passes if MAD rejection actually ran: a weaker fixture (e.g. an
    # odd-sized symmetric cluster) can recover the true value from the
    # median alone even with rejection disabled, proving nothing.
    row, col = 5, 30
    true_range = 10.0
    points = [
        _point_at_pixel(row, col, WIDTH, HEIGHT, H_FOV, V_FOV, 9.0),
        _point_at_pixel(row, col, WIDTH, HEIGHT, H_FOV, V_FOV, 11.0),
        _point_at_pixel(row, col, WIDTH, HEIGHT, H_FOV, V_FOV, 400.0),
    ]

    image = project_to_range_image(np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV, k=3.5)
    reconstructed = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)

    assert reconstructed.shape == (1, 3)
    recovered_range = np.linalg.norm(reconstructed[0])
    assert abs(recovered_range - true_range) < 1e-6

    expected_point = _point_at_pixel(row, col, WIDTH, HEIGHT, H_FOV, V_FOV, true_range)
    assert np.allclose(reconstructed[0], expected_point, atol=1e-6)


def test_reconstruction_suppresses_known_gaussian_like_noise():
    # Six explicit, hand-picked noisy samples of a known true distance
    # (max individual deviation 0.1) at one pixel. The median-based
    # pipeline should recover the true distance far more tightly than
    # any single noisy sample (atol well under the 0.1 max noise), the
    # concrete "accuracy under noise" guarantee this project exists to
    # demonstrate.
    row, col = 8, 40
    true_range = 20.0
    noisy_samples = [19.95, 20.05, 19.90, 20.10, 19.98, 20.02]
    assert max(abs(s - true_range) for s in noisy_samples) == pytest.approx(0.1)  # sanity-check the fixture

    points = [
        _point_at_pixel(row, col, WIDTH, HEIGHT, H_FOV, V_FOV, r) for r in noisy_samples
    ]
    image = project_to_range_image(np.array(points), WIDTH, HEIGHT, H_FOV, V_FOV)
    reconstructed = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)

    recovered_range = np.linalg.norm(reconstructed[0])
    assert abs(recovered_range - true_range) <= 0.05
