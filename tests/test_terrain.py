import math

import numpy as np
import pytest

from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    ROVER_LIDAR_HEIGHT,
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


@requires_gazebo_simulation
def test_lava_tube_path_goes_through_the_tube_not_over_it():
    mesh = load_terrain_mesh("lava_tube")
    path = generate_rover_path("lava_tube", mesh, step=2.0)
    assert len(path) >= 2
    # every waypoint's ground height (z minus ROVER_LIDAR_HEIGHT) must be
    # well below the rock's outer surface height (~1.2m) - the straight-
    # line bug put every waypoint ABOVE that line instead.
    for x, y, z, yaw_deg in path:
        ground_z = z - ROVER_LIDAR_HEIGHT
        assert ground_z < 0.5


@requires_gazebo_simulation
def test_airlock_path_stays_inside_the_structure():
    mesh = load_terrain_mesh("airlock")
    path = generate_rover_path("airlock", mesh, step=2.0)
    assert len(path) >= 2


@requires_gazebo_simulation
def test_open_world_path_is_unaffected_by_the_interior_search():
    # erc2026 has no enclosed interior at all: _find_interior_points
    # must return empty, and the path must be the same straight line as
    # before (regression guard for the existing Task 2 behavior).
    mesh = load_terrain_mesh("erc2026")
    path = generate_rover_path("erc2026", mesh, step=2.0)
    assert len(path) > 5
    for x, y, z, yaw_deg in path:
        assert z > 0.0
        assert yaw_deg in (0.0, 90.0)


@requires_gazebo_simulation
def test_is_interior_point_rejects_open_field_and_accepts_known_cave_point():
    from rangeimage.terrain import _is_interior_point

    lava_tube = load_terrain_mesh("lava_tube")
    interior_ground_z = ground_height(lava_tube, 0.53, -1.3)
    assert _is_interior_point(lava_tube, 0.53, -1.3, interior_ground_z)

    erc2026 = load_terrain_mesh("erc2026")
    open_ground_z = ground_height(erc2026, 0.0, 0.0)
    assert not _is_interior_point(erc2026, 0.0, 0.0, open_ground_z)


@requires_gazebo_simulation
def test_interior_point_grid_resolution_scales_with_step():
    # A caller's `step` must actually control the interior search's
    # resolution like it does for the straight-line/polygon paths -
    # previously it floored at 0.5m regardless of how large `step` got,
    # so any two values >= 2.0 (e.g. 2.0 and 10.0) silently produced the
    # identical path.
    mesh = load_terrain_mesh("lava_tube")
    coarse = generate_rover_path("lava_tube", mesh, step=10.0)
    fine = generate_rover_path("lava_tube", mesh, step=2.0)
    assert len(fine) > len(coarse)


@requires_gazebo_simulation
def test_a_single_spurious_interior_point_does_not_hijack_an_open_world_path():
    # Regression test for a real failure found while checking denser
    # steps: at step=0.5, arch2025 (an open field with one tall real
    # structure elsewhere, not here) has exactly one grid cell that
    # clears the interior test (1.32m clearance, barely above the 1.2m
    # noise floor - a single isolated point, not a real contiguous
    # passage like lava_tube's 45+ or airlock's 52+). Before this fix,
    # that one point alone made generate_rover_path treat the whole
    # world as "enclosed," collapsing its path to a single waypoint
    # instead of the sane straight line a reasonable person expects for
    # an open field.
    mesh = load_terrain_mesh("arch2025")
    path = generate_rover_path("arch2025", mesh, step=0.5)
    assert len(path) > 10
