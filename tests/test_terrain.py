import math

import pytest

from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    TERRAIN_WORLDS,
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
