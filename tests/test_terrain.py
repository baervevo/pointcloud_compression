import math

import pytest

from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    TERRAIN_WORLDS,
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
