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

from pathlib import Path

import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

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
