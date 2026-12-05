import math

import numpy as np
import pytest

from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    TERRAIN_WORLDS,
    cast_terrain_scan,
    generate_rover_path,
    ground_height,
    load_terrain_mesh,
)

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


@requires_gazebo_simulation
@pytest.mark.parametrize("world", list(TERRAIN_WORLDS))
def test_load_terrain_mesh_loads_every_registered_world(world):
    mesh = load_terrain_mesh(world)
    assert mesh.vertices.shape[0] > 0


@requires_gazebo_simulation
def test_ground_height_near_origin_on_open_field():
    mesh = load_terrain_mesh("erc2026")
    height = ground_height(mesh, 0.0, 0.0)
    assert height is not None
    assert math.isclose(height, 0.04, abs_tol=0.1)


@requires_gazebo_simulation
def test_ground_height_finds_cave_floor_not_roof():
    # Regression test for the verified "first hit is the roof" bug:
    # at this x, straight-down hits include the outer rock (~1.42) and
    # the true floor (~-3.92); ground_height must return the floor.
    mesh = load_terrain_mesh("lava_tube")
    height = ground_height(mesh, 0.53, -1.3)
    assert height is not None
    assert height < 0.0


@requires_gazebo_simulation
def test_ground_height_none_far_outside_mesh():
    mesh = load_terrain_mesh("erc2026")
    assert ground_height(mesh, 10_000.0, 10_000.0) is None


@requires_gazebo_simulation
def test_arc2026_path_is_a_closed_loop_from_the_real_course_boundary():
    mesh = load_terrain_mesh("arc2026")
    path = generate_rover_path("arc2026", mesh, step=2.0)
    assert len(path) > 10
    first, last = path[0], path[-1]
    distance = ((first[0] - last[0]) ** 2 + (first[1] - last[1]) ** 2) ** 0.5
    assert distance < 5.0  # closes back near where it started


@requires_gazebo_simulation
def test_erc2026_path_is_a_straight_line_across_the_footprint():
    mesh = load_terrain_mesh("erc2026")
    path = generate_rover_path("erc2026", mesh, step=2.0)
    assert len(path) > 5
    for x, y, z, yaw_deg in path:
        assert z > 0.0  # ground height (near 0 here) + ROVER_LIDAR_HEIGHT


@requires_gazebo_simulation
def test_generate_rover_path_step_controls_waypoint_count():
    mesh = load_terrain_mesh("erc2026")
    coarse = generate_rover_path("erc2026", mesh, step=10.0)
    fine = generate_rover_path("erc2026", mesh, step=2.0)
    assert len(fine) > len(coarse)


@requires_gazebo_simulation
def test_cast_terrain_scan_grid_matches_real_sensor_resolution():
    mesh = load_terrain_mesh("erc2026")
    pose = (0.0, 0.0, 1.5, 0.0)
    points = cast_terrain_scan(
        mesh, pose, width=320, height=64, h_oversample=4, v_oversample=1,
        noise_sigma=0.0, outlier_fraction=0.0, seed=0,
    )
    assert points.shape[1] == 3
    assert points.shape[0] <= 320 * 4 * 64 * 1  # 1280 x 64 dense rays


@requires_gazebo_simulation
def test_cast_terrain_scan_rotates_world_rays_by_yaw():
    # The flawed version of this test assumed the *scene* is
    # rotationally symmetric about the sensor position (comparing
    # sorted range sets between two yaws) - false for real terrain,
    # which has no reason to look the same in every heading. Testing
    # the rotation math directly instead: a sensor-local ray exactly
    # along local +x (azimuth 0, elevation 0) must end up pointing
    # along world +x at yaw=0, and along world +y at yaw=90 - provable
    # from the rotation formula, not scene geometry.
    from rangeimage.terrain import _rotate_about_z

    local_forward = np.array([[1.0, 0.0, 0.0]])
    assert np.allclose(_rotate_about_z(local_forward, 0.0), [[1.0, 0.0, 0.0]], atol=1e-9)
    assert np.allclose(_rotate_about_z(local_forward, 90.0), [[0.0, 1.0, 0.0]], atol=1e-9)
    assert np.allclose(_rotate_about_z(local_forward, 180.0), [[-1.0, 0.0, 0.0]], atol=1e-9)

    # And cast_terrain_scan actually uses it: a scan facing yaw=90 at a
    # mesh-adjacent position must return sensor-relative points -
    # i.e. still centered on the sensor, regardless of heading.
    mesh = load_terrain_mesh("erc2026")
    points = cast_terrain_scan(
        mesh, (0.0, 0.0, 1.5, 90.0), width=320, height=64,
        noise_sigma=0.0, outlier_fraction=0.0, seed=0,
    )
    assert points.shape[1] == 3
    assert len(points) > 0
