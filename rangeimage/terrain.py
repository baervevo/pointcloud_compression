"""Real terrain scans: ray-cast a simulated Livox Mid-360 against the
real terrain meshes in an external `gazebo_simulation` checkout.

The sensor spec below is copied, not guessed, from
`scorpio_sim_description/urdf/sensors.xacro`'s `mid360` `gpu_lidar`:
360deg horizontal x -7deg..+52deg vertical, 1280x64 ray grid, 0.1-40m
range, Gaussian noise sigma=0.02. `ROVER_LIDAR_HEIGHT` is hand-traced
from `~/git/core/description/urdf/scorpio9.urdf.xacro`'s fixed joints
`base_footprint -> base_link` (z=0.383) -> `mast_link` (z=0.692022) ->
`lidar_link` (z=-0.037338); their sum, 1.037684, is the sensor's height
above the ground when the rover is level.

`gazebo_simulation` is an external, user-specific checkout this project
doesn't own - its path is always a parameter/default, never hardcoded
without being overridable.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import tqdm
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from rangeimage.geometry import azimuth_elevation_for_pixel
from rangeimage.sensor_noise import apply_sensor_noise

DEFAULT_GAZEBO_SIMULATION_ROOT = Path("~/git/core/gazebo_simulation").expanduser()

# World name -> mesh pieces, each (path relative to the root, pose).
# Pose is (x, y, z, yaw_deg): translate, then rotate about Z. Every
# world is a single piece at identity pose except `airlock`, which is
# two separate files that only form a coherent structure once placed
# at the relative poses their shared model.sdf gives them (confirmed
# by reading it - loading either piece alone, or both at their raw
# file-local origins, gives a broken/overlapping structure). No mesh's
# own internal SDF pose, nor the pose that places a whole terrain into
# one shared Gazebo world, is applied otherwise: nothing here needs
# different terrains to share one common frame.
_IDENTITY_POSE = (0.0, 0.0, 0.0, 0.0)
TERRAIN_WORLDS: dict[str, tuple[tuple[str, tuple[float, float, float, float]], ...]] = {
    "erc2026": (
        ("scorpio_sim_worlds/models/erc2026/meshes/erc2026_collision.stl", _IDENTITY_POSE),
    ),
    "arc2026": (
        ("scorpio_sim_worlds/models/arc2026/meshes/arc2026_collision.stl", _IDENTITY_POSE),
    ),
    "arch2025": (
        ("scorpio_sim_worlds/models/arch2025/meshes/arch2025_collision.stl", _IDENTITY_POSE),
    ),
    "lava_tube": (
        ("scorpio_sim_worlds/models/lava_tube/meshes/lava_tube.obj", _IDENTITY_POSE),
    ),
    "airlock": (
        ("scorpio_sim_worlds/models/airlock/meshes/airlock_corridor.obj", (0.0, 0.0, 1.78, 0.0)),
        ("scorpio_sim_worlds/models/airlock/meshes/airlock_dome.obj", (-1.58, -0.99, -0.08, -90.0)),
    ),
}

LIVOX_MID360_H_FOV = (-180.0, 180.0)
LIVOX_MID360_V_FOV = (-7.0, 52.0)
LIVOX_MID360_MAX_RANGE = 40.0
# base_footprint->base_link (0.383) + base_link->mast_link (0.692022)
# + mast_link->lidar_link (-0.037338), scorpio9.urdf.xacro.
ROVER_LIDAR_HEIGHT = 0.383 + 0.692022 - 0.037338

_GROUND_NORMAL_Z_THRESHOLD = 0.5


def _pose_transform(pose: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, yaw_deg = pose
    yaw = np.radians(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [c, -s, 0.0, x],
            [s, c, 0.0, y],
            [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def load_terrain_mesh(
    world: str, gazebo_simulation_root: Path = DEFAULT_GAZEBO_SIMULATION_ROOT
) -> trimesh.Trimesh:
    """Load a registered terrain world as one Embree-ray-castable mesh."""
    pieces = []
    for relative_path, pose in TERRAIN_WORLDS[world]:
        piece = trimesh.load(gazebo_simulation_root / relative_path, force="mesh")
        piece.apply_transform(_pose_transform(pose))
        pieces.append(piece)

    mesh = trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    mesh.ray = RayMeshIntersector(mesh)
    return mesh


def ground_height(
    mesh: trimesh.Trimesh, x: float, y: float, search_height: float = 200.0
) -> float | None:
    """Height of the walkable ground beneath (x, y), or None if there is none.

    Casts straight down and considers every surface the ray crosses
    (not just the first): a naive first-hit rule returns a cave's roof
    rather than its floor wherever the ray crosses more than one
    surface (verified against the real lava_tube/airlock meshes). Among
    hits whose face normal points upward enough to be walkable, returns
    the lowest - the actual floor, not a shelf or ledge above it.
    """
    origins = np.array([[x, y, search_height]])
    directions = np.array([[0.0, 0.0, -1.0]])
    locations, _, triangle_indices = mesh.ray.intersects_location(
        origins, directions, multiple_hits=True
    )
    if len(locations) == 0:
        return None

    normals = mesh.face_normals[triangle_indices]
    walkable = normals[:, 2] > _GROUND_NORMAL_Z_THRESHOLD
    if not np.any(walkable):
        return None

    return float(np.min(locations[walkable, 2]))


def _resample_closed_polygon(
    vertices: np.ndarray, step: float
) -> list[tuple[float, float, float]]:
    """Points every `step` meters of arc length around a closed polygon.

    Returns (x, y, yaw_deg) triples; `yaw_deg` is the heading of travel
    at that point (toward the next polygon vertex along the segment it
    falls on).
    """
    next_vertices = np.roll(vertices, -1, axis=0)
    segment_vectors = next_vertices - vertices
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    cumulative_start = np.concatenate([[0.0], np.cumsum(segment_lengths)[:-1]])
    perimeter = float(np.sum(segment_lengths))

    waypoints = []
    n_steps = int(perimeter // step) + 1
    for i in range(n_steps):
        s = (i * step) % perimeter
        segment_idx = int(np.searchsorted(cumulative_start, s, side="right")) - 1
        segment_idx = max(0, min(segment_idx, len(vertices) - 1))
        local_s = s - cumulative_start[segment_idx]
        length = segment_lengths[segment_idx]
        t = local_s / length if length > 0 else 0.0
        point = vertices[segment_idx] + t * segment_vectors[segment_idx]
        yaw_deg = np.degrees(
            np.arctan2(segment_vectors[segment_idx, 1], segment_vectors[segment_idx, 0])
        )
        waypoints.append((float(point[0]), float(point[1]), float(yaw_deg)))
    return waypoints


def _straight_line_across_footprint(
    mesh: trimesh.Trimesh, step: float
) -> list[tuple[float, float, float]]:
    """Points every `step` meters along the longer axis of mesh's XY footprint."""
    (xmin, ymin, _), (xmax, ymax, _) = mesh.bounds
    x_span, y_span = xmax - xmin, ymax - ymin

    waypoints = []
    n_steps = int(max(x_span, y_span) // step) + 1
    if x_span >= y_span:
        y = (ymin + ymax) / 2.0
        for i in range(n_steps):
            x = xmin + i * step
            waypoints.append((float(x), float(y), 0.0))
    else:
        x = (xmin + xmax) / 2.0
        for i in range(n_steps):
            y = ymin + i * step
            waypoints.append((float(x), float(y), 90.0))
    return waypoints


# A real enclosed passage's interior-point grid search finds dozens of
# points (lava_tube: 45+, airlock: 52+ at the default step); a single
# isolated point or two that happens to clear the clearance test (e.g.
# a 1.32m clearance found at one cell in arch2025, an open field, at a
# fine grid resolution - mesh triangulation noise, not a real passage)
# is not a passable structure and must not hijack generate_rover_path
# into a degenerate near-empty "path."
_MIN_INTERIOR_POINTS_FOR_A_REAL_PASSAGE = 5


def _is_interior_point(
    mesh: trimesh.Trimesh,
    x: float,
    y: float,
    ground_z: float,
    min_ceiling_height: float = 1.2,
    max_ceiling_height: float = 5.0,
) -> bool:
    """Whether (x, y, ground_z) sits inside an enclosed, passable space:
    a ceiling between `min_ceiling_height` and `max_ceiling_height`
    above it. Real open-field points tested have no hit at all above
    them; real cave/structure interior points have one at 1.5-1.9m.
    `min_ceiling_height` exists because raw terrain mesh triangulation
    noise can put a second surface a few centimeters above the first
    (e.g. a found-but-rejected erc2026 candidate had a 0.12m "ceiling") -
    not a passable gap, just noise; a real passage has enough clearance
    for the rover to physically fit.
    """
    origin = np.array([[x, y, ground_z + 0.1]])
    direction = np.array([[0.0, 0.0, 1.0]])
    locations, index_ray, _ = mesh.ray.intersects_location(origin, direction, multiple_hits=False)
    if len(index_ray) == 0:
        return False
    clearance = locations[0, 2] - ground_z
    return bool(min_ceiling_height <= clearance <= max_ceiling_height)


def _find_interior_points(
    mesh: trimesh.Trimesh, step: float
) -> list[tuple[float, float, float]]:
    """Grid-sample the mesh's XY footprint for walkable, enclosed points.

    Empty for a world with no enclosed interior at all (every candidate
    either has no ground beneath it or no ceiling above it) - that's
    the signal `generate_rover_path` uses to fall back to the straight
    line instead.

    Resolution scales with `step` like the straight-line/polygon paths'
    spacing does (a caller asking for a coarser `step` gets a coarser,
    faster search); the `0.1` floor only guards against a pathologically
    tiny `step` making this grid-search the bbox at a prohibitive
    resolution, it does not cap `step`'s effect in the other direction.
    """
    (xmin, ymin, _), (xmax, ymax, _) = mesh.bounds
    grid_step = max(step / 4, 0.1)

    xs = np.arange(xmin, xmax + grid_step, grid_step)
    ys = np.arange(ymin, ymax + grid_step, grid_step)

    found = []
    for x, y in tqdm.tqdm(
        itertools.product(xs, ys), total=len(xs) * len(ys), desc="Interior-point search", leave=False
    ):
        ground_z = ground_height(mesh, float(x), float(y))
        if ground_z is None:
            continue
        if _is_interior_point(mesh, float(x), float(y), ground_z):
            found.append((float(x), float(y), ground_z))
    return found


def _order_by_nearest_neighbor(
    points: list[tuple[float, float, float]]
) -> list[tuple[float, float, float]]:
    """Greedy nearest-neighbor chain, starting from the point closest
    to the origin - a cheap, good-enough traversal order for the small
    point sets an enclosed structure's interior produces.
    """
    remaining = list(points)
    start_idx = min(range(len(remaining)), key=lambda i: remaining[i][0] ** 2 + remaining[i][1] ** 2)
    ordered = [remaining.pop(start_idx)]
    while remaining:
        last = ordered[-1]
        next_idx = min(
            range(len(remaining)),
            key=lambda i: (remaining[i][0] - last[0]) ** 2 + (remaining[i][1] - last[1]) ** 2,
        )
        ordered.append(remaining.pop(next_idx))
    return ordered


def _xy_yaw_from_ordered_points(
    points: list[tuple[float, float, float]]
) -> list[tuple[float, float, float]]:
    """(x, y, yaw_deg) triples from an ordered point chain; yaw is the
    heading to the next point (the last point repeats its predecessor's
    heading, or 0 for a single-point chain)."""
    xy_yaw = []
    for i, (x, y, _) in enumerate(points):
        if i + 1 < len(points):
            nx, ny, _ = points[i + 1]
        elif i > 0:
            nx, ny = x + (x - points[i - 1][0]), y + (y - points[i - 1][1])
        else:
            nx, ny = x, y
        yaw_deg = float(np.degrees(np.arctan2(ny - y, nx - x))) if (nx, ny) != (x, y) else 0.0
        xy_yaw.append((x, y, yaw_deg))
    return xy_yaw


def generate_rover_path(
    world: str,
    mesh: trimesh.Trimesh,
    step: float = 2.0,
    gazebo_simulation_root: Path = DEFAULT_GAZEBO_SIMULATION_ROOT,
) -> list[tuple[float, float, float, float]]:
    """A driving path across `world`: a real surveyed loop where one
    exists (`arc2026`'s course-boundary centerline); an interior-point
    search when the world has an enclosed structure (a passage with a
    ceiling, not just open sky above); a straight line across the
    footprint's longer axis otherwise.

    Each waypoint is `(x, y, z, yaw_deg)`; `z` is `ground_height(...) +
    ROVER_LIDAR_HEIGHT`. Waypoints where `ground_height` finds no
    walkable surface are dropped.
    """
    if world == "arc2026":
        fence_path = gazebo_simulation_root / "scorpio_sim_worlds/models/arc2026/fence_area.csv"
        data_lines = [
            line
            for line in fence_path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ][1:]  # drop the "x,y" header, comments already excluded
        vertices = np.array([[float(v) for v in line.split(",")] for line in data_lines])
        xy_yaw = _resample_closed_polygon(vertices, step)
    else:
        interior_points = _find_interior_points(mesh, step)
        if len(interior_points) >= _MIN_INTERIOR_POINTS_FOR_A_REAL_PASSAGE:
            ordered = _order_by_nearest_neighbor(interior_points)
            xy_yaw = _xy_yaw_from_ordered_points(ordered)
        else:
            xy_yaw = _straight_line_across_footprint(mesh, step)

    path = []
    for x, y, yaw_deg in tqdm.tqdm(xy_yaw, desc="Rover path ground heights", leave=False):
        height = ground_height(mesh, x, y)
        if height is None:
            continue
        path.append((x, y, height + ROVER_LIDAR_HEIGHT, yaw_deg))
    return path


def _rotate_about_z(directions: np.ndarray, yaw_deg: float) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    return np.stack([c * x - s * y, s * x + c * y, z], axis=1)


def cast_terrain_scan(
    mesh: trimesh.Trimesh,
    pose: tuple[float, float, float, float],
    width: int,
    height: int,
    h_fov: tuple[float, float] = LIVOX_MID360_H_FOV,
    v_fov: tuple[float, float] = LIVOX_MID360_V_FOV,
    h_oversample: int = 4,
    v_oversample: int = 1,
    noise_sigma: float = 0.02,
    outlier_fraction: float = 0.03,
    jitter_frac: float = 0.5,
    max_range: float = LIVOX_MID360_MAX_RANGE,
    seed: int | None = None,
) -> np.ndarray:
    """Cast a Mid-360-spec scan from `pose` against `mesh`.

    `pose` is `(x, y, z, yaw_deg)` in the mesh's own coordinate frame.
    `h_oversample`/`v_oversample` are independent (unlike
    `generate_synthetic_scene`'s single shared `oversample`): a real
    Livox has a fixed 64 physical beam lines, which cannot be
    oversampled the way azimuth angle can, so `v_oversample` defaults
    to 1 - `width=320, height=64, h_oversample=4, v_oversample=1`
    reproduces the real 1280x64 raycast grid exactly.

    Returns sensor-relative XYZ points (same convention as
    `generate_synthetic_scene`), not world-frame ones.
    """
    rng = np.random.default_rng(seed)

    width_os = width * h_oversample
    height_os = height * v_oversample
    row_grid, col_grid = np.meshgrid(
        np.arange(height_os), np.arange(width_os), indexing="ij"
    )
    rows = row_grid.ravel()
    cols = col_grid.ravel()

    azimuth_deg, elevation_deg = azimuth_elevation_for_pixel(
        rows, cols, width_os, height_os, h_fov, v_fov
    )

    h_bin = (h_fov[1] - h_fov[0]) / width_os
    v_bin = (v_fov[1] - v_fov[0]) / height_os
    n = azimuth_deg.shape[0]
    azimuth_deg = azimuth_deg + rng.uniform(-0.5, 0.5, size=n) * jitter_frac * h_bin
    elevation_deg = elevation_deg + rng.uniform(-0.5, 0.5, size=n) * jitter_frac * v_bin
    elevation_deg = np.clip(elevation_deg, v_fov[0], v_fov[1])

    az_r = np.radians(azimuth_deg)
    el_r = np.radians(elevation_deg)
    local_directions = np.stack(
        [
            np.cos(el_r) * np.cos(az_r),
            np.cos(el_r) * np.sin(az_r),
            np.sin(el_r),
        ],
        axis=1,
    )

    x, y, z, yaw_deg = pose
    position = np.array([x, y, z])
    world_directions = _rotate_about_z(local_directions, yaw_deg)
    world_origins = np.tile(position, (n, 1))

    locations, index_ray, _ = mesh.ray.intersects_location(
        world_origins, world_directions, multiple_hits=False
    )
    clean_distances = np.full(n, np.inf)
    if len(index_ray) > 0:
        clean_distances[index_ray] = np.linalg.norm(locations - position, axis=1)

    return apply_sensor_noise(
        clean_distances, local_directions, rng, noise_sigma, outlier_fraction, max_range
    )
