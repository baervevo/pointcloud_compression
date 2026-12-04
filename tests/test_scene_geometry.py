import numpy as np

from rangeimage.scene_geometry import intersect_ray_box, intersect_ray_cylinder


def test_intersect_ray_box_exit_distance_from_inside():
    # Sensor at origin, inside a box spanning [-5, 5] in x/y and [-2, 2] in z.
    # A ray straight along +x should exit at x=5 -> distance 5.
    directions = np.array([[1.0, 0.0, 0.0]])
    t_near, t_far, hit = intersect_ray_box(
        directions, box_min=np.array([-5.0, -5.0, -2.0]), box_max=np.array([5.0, 5.0, 2.0])
    )
    assert hit[0]
    assert np.isclose(t_far[0], 5.0)


def test_intersect_ray_box_entry_distance_from_outside():
    # Box centered at (10, 0, 0), half-extent 1 in all axes. Ray along +x
    # from origin should hit the near face at x=9.
    directions = np.array([[1.0, 0.0, 0.0]])
    t_near, t_far, hit = intersect_ray_box(
        directions, box_min=np.array([9.0, -1.0, -1.0]), box_max=np.array([11.0, 1.0, 1.0])
    )
    assert hit[0]
    assert np.isclose(t_near[0], 9.0)
    assert np.isclose(t_far[0], 11.0)


def test_intersect_ray_box_miss():
    # Box well off the ray's path.
    directions = np.array([[1.0, 0.0, 0.0]])
    t_near, t_far, hit = intersect_ray_box(
        directions, box_min=np.array([-1.0, 10.0, -1.0]), box_max=np.array([1.0, 12.0, 1.0])
    )
    assert not hit[0]


def test_intersect_ray_cylinder_hits_side():
    # Vertical cylinder at (5, 0), radius 1, z in [-1, 1]. Ray along +x at z=0
    # should hit the near wall at x=4.
    directions = np.array([[1.0, 0.0, 0.0]])
    t, hit = intersect_ray_cylinder(
        directions, center_xy=(5.0, 0.0), radius=1.0, z_range=(-1.0, 1.0)
    )
    assert hit[0]
    assert np.isclose(t[0], 4.0)


def test_intersect_ray_cylinder_misses_outside_z_range():
    # Ray angled steeply upward exits the cylinder's z-range before reaching it.
    directions = np.array([[1.0, 0.0, 5.0]])
    t, hit = intersect_ray_cylinder(
        directions, center_xy=(5.0, 0.0), radius=1.0, z_range=(-1.0, 1.0)
    )
    assert not hit[0]


def test_intersect_ray_cylinder_misses_wide_of_axis():
    directions = np.array([[1.0, 10.0, 0.0]])
    t, hit = intersect_ray_cylinder(
        directions, center_xy=(5.0, 0.0), radius=1.0, z_range=(-1.0, 1.0)
    )
    assert not hit[0]


def test_intersect_ray_box_handles_zero_direction_on_zero_bound_axis():
    # Box spans x in [0, 2] (a bound exactly at the origin's x=0 plane),
    # y in [-1, 1], z in [-1, 1]. A ray with zero x-direction grazes along
    # that x=0 face forever: x stays at 0, which is inside [0, 2], so the
    # x-slab imposes no constraint and the hit is governed entirely by the
    # y-slab (entering at y=-1, exiting at y=1). Naively this computes
    # 1/0 -> inf and then 0.0 * inf -> NaN, which must not corrupt the
    # other axes' real intersection.
    directions = np.array([[0.0, 1.0, 0.0]])
    t_near, t_far, hit = intersect_ray_box(
        directions, box_min=np.array([0.0, -1.0, -1.0]), box_max=np.array([2.0, 1.0, 1.0])
    )
    assert not np.isnan(t_near[0])
    assert not np.isnan(t_far[0])
    assert hit[0]
    assert np.isclose(t_near[0], -1.0)
    assert np.isclose(t_far[0], 1.0)
