import numpy as np

from rangeimage.reconstruction import reconstruct_point_cloud

H_FOV = (-180.0, 180.0)
V_FOV = (-24.8, 2.0)
WIDTH = 36
HEIGHT = 16


def test_reconstruct_skips_nan_pixels():
    image = np.full((HEIGHT, WIDTH), np.nan)
    image[5, 10] = 12.0
    points = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert points.shape == (1, 3)


def test_reconstruct_point_has_correct_range():
    image = np.full((HEIGHT, WIDTH), np.nan)
    image[5, 10] = 12.0
    points = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert np.isclose(np.linalg.norm(points[0]), 12.0, atol=1e-6)


def test_reconstruct_empty_image_gives_no_points():
    image = np.full((HEIGHT, WIDTH), np.nan)
    points = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert points.shape == (0, 3)


def test_project_reconstruct_round_trip_matches_original_pixel():
    from rangeimage.projection import project_to_range_image

    row, col = 5, 10
    from rangeimage.geometry import azimuth_elevation_for_pixel

    az, el = azimuth_elevation_for_pixel(
        np.array([row]), np.array([col]), WIDTH, HEIGHT, H_FOV, V_FOV
    )
    az_r, el_r = np.radians(az[0]), np.radians(el[0])
    point = [
        12.0 * np.cos(el_r) * np.cos(az_r),
        12.0 * np.cos(el_r) * np.sin(az_r),
        12.0 * np.sin(el_r),
    ]
    image = project_to_range_image(np.array([point]), WIDTH, HEIGHT, H_FOV, V_FOV)
    reconstructed = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)

    assert reconstructed.shape == (1, 3)
    assert np.allclose(reconstructed[0], point, atol=1e-6)


def test_reconstruct_vertex_map_matches_sparse_reconstruction():
    image = np.full((HEIGHT, WIDTH), np.nan)
    image[5, 10] = 12.0
    image[3, 20] = 8.0
    from rangeimage.reconstruction import reconstruct_vertex_map
    vmap = reconstruct_vertex_map(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert vmap.shape == (HEIGHT, WIDTH, 3)
    assert np.all(np.isnan(vmap[0, 0]))
    sparse = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert np.allclose(vmap[5, 10], sparse[0], atol=1e-9) or np.allclose(
        vmap[5, 10], sparse[1], atol=1e-9
    )
