"""Visual QA for the real-terrain scanning pipeline: for each requested
Gazebo terrain world, render a handful of waypoints along its driving
path as a point-cloud scatter and a range-image heatmap, matching
`demo.py`'s figure-saving conventions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tqdm

from rangeimage.projection import project_to_range_image
from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    LIVOX_MID360_H_FOV,
    LIVOX_MID360_V_FOV,
    TERRAIN_WORLDS,
    cast_terrain_scan,
    generate_rover_path,
    load_terrain_mesh,
)


def _save_point_cloud_figure(points: np.ndarray, title: str, path: Path) -> None:
    ranges = np.linalg.norm(points, axis=1)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        points[:, 0], points[:, 1], points[:, 2], c=ranges, cmap="viridis", s=1
    )
    fig.colorbar(scatter, ax=ax, label="range (m)", shrink=0.6)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_range_image_figure(range_image: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(range_image, cmap="viridis", aspect="auto")
    fig.colorbar(im, ax=ax, label="range (m)")
    ax.set_title(title)
    ax.set_xlabel("azimuth bin")
    ax.set_ylabel("elevation bin")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(
    worlds: tuple[str, ...] = tuple(TERRAIN_WORLDS),
    output_dir: str = "terrain_output",
    samples_per_world: int = 3,
    width: int = 320,
    height: int = 64,
    seed: int = 0,
    gazebo_simulation_root: Path = DEFAULT_GAZEBO_SIMULATION_ROOT,
) -> list[str]:
    """Render point-cloud and range-image figures for sampled waypoints.

    Picks `samples_per_world` waypoints spread evenly across each
    requested world's driving path and saves two figures per waypoint.
    Returns the list of saved figure paths (as strings).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for world in tqdm.tqdm(worlds, desc="Worlds"):
        mesh = load_terrain_mesh(world, gazebo_simulation_root)
        path = generate_rover_path(world, mesh, gazebo_simulation_root=gazebo_simulation_root)
        if not path:
            continue

        n_samples = min(samples_per_world, len(path))
        sample_indices = np.linspace(0, len(path) - 1, n_samples, dtype=int)

        for sample_i, waypoint_idx in enumerate(sample_indices):
            pose = path[waypoint_idx]
            points = cast_terrain_scan(
                mesh,
                pose,
                width,
                height,
                h_fov=LIVOX_MID360_H_FOV,
                v_fov=LIVOX_MID360_V_FOV,
                seed=seed + waypoint_idx,
            )
            range_image = project_to_range_image(
                points, width, height, LIVOX_MID360_H_FOV, LIVOX_MID360_V_FOV
            )

            point_cloud_path = out_dir / f"{world}_{sample_i}_point_cloud.png"
            _save_point_cloud_figure(
                points, f"{world} waypoint {waypoint_idx} point cloud", point_cloud_path
            )
            saved_paths.append(point_cloud_path)

            range_image_path = out_dir / f"{world}_{sample_i}_range_image.png"
            _save_range_image_figure(
                range_image, f"{world} waypoint {waypoint_idx} range image", range_image_path
            )
            saved_paths.append(range_image_path)

    return [str(p) for p in saved_paths]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", default=list(TERRAIN_WORLDS))
    parser.add_argument("--output-dir", default="terrain_output")
    parser.add_argument("--samples-per-world", type=int, default=3)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    paths = main(
        worlds=tuple(args.worlds),
        output_dir=args.output_dir,
        samples_per_world=args.samples_per_world,
        width=args.width,
        height=args.height,
        seed=args.seed,
    )
    print("Saved figures:")
    for p in paths:
        print(f"  {p}")
