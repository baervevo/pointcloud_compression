"""Runnable demo: synthetic scene -> range image -> reconstruction.

Produces five static PNG figures under an output directory:

1. The original synthetic point cloud, colored by range.
2. The range image, with vs. without MAD outlier rejection, side by
   side, plus an absolute-difference panel.
3. The reconstructed (post round-trip) point cloud vs. the original.
4. A per-pixel occupancy histogram (raw points aggregated per pixel).
5. The estimated surface normals, as an RGB normal map.

Usage: ``python demo.py [--output-dir output] [--width 180] [--height 64]``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from rangeimage.channels import normals_channel
from rangeimage.projection import DEFAULT_H_FOV, DEFAULT_V_FOV, project_to_range_image
from rangeimage.reconstruction import reconstruct_point_cloud
from rangeimage.synthetic import generate_synthetic_scene


def _save_point_cloud_figure(points: np.ndarray, path: Path) -> None:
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
    ax.set_title("Original synthetic point cloud")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_range_image_comparison_figure(
    without_rejection: np.ndarray, with_rejection: np.ndarray, path: Path
) -> None:
    vmax = np.nanmax(
        np.concatenate([without_rejection.ravel(), with_rejection.ravel()])
    )
    diff = np.abs(with_rejection - without_rejection)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    cmap = plt.get_cmap("viridis").with_extremes(bad="black")
    for ax, image, title in (
        (axes[0], without_rejection, "Without outlier rejection"),
        (axes[1], with_rejection, "With MAD outlier rejection"),
    ):
        im = ax.imshow(
            np.ma.masked_invalid(image), cmap=cmap, vmin=0, vmax=vmax, aspect="auto"
        )
        ax.set_title(title)
        ax.set_ylabel("row (elevation)")
    fig.colorbar(im, ax=axes[:2], label="range (m), black = empty pixel", shrink=0.8)

    diff_cmap = plt.get_cmap("hot").with_extremes(bad="black")
    # Sub-centimeter shifts come from ordinary MAD trimming of Gaussian
    # sampling noise on an already-good median; only count changes large
    # enough to matter as "rejection changed the reported value".
    n_changed = int(np.sum(np.nan_to_num(diff, nan=0.0) > 0.01))
    diff_im = axes[2].imshow(
        np.ma.masked_invalid(diff), cmap=diff_cmap, vmin=0, aspect="auto"
    )
    axes[2].set_title(
        f"|with - without| ({n_changed} pixel(s) changed by rejection)"
    )
    axes[2].set_ylabel("row (elevation)")
    axes[2].set_xlabel("column (azimuth)")
    fig.colorbar(diff_im, ax=axes[2], label="|Δ range| (m)", shrink=0.8)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_reconstruction_comparison_figure(
    original: np.ndarray, reconstructed: np.ndarray, path: Path
) -> None:
    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(original[:, 0], original[:, 1], original[:, 2], s=1, c="tab:blue")
    ax1.set_title(f"Original ({len(original)} points)")

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(
        reconstructed[:, 0], reconstructed[:, 1], reconstructed[:, 2], s=4, c="tab:orange"
    )
    ax2.set_title(f"Reconstructed from range image ({len(reconstructed)} points)")

    for ax in (ax1, ax2):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    fig.suptitle("Lossy round trip: original vs. range-image reconstruction")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_occupancy_histogram_figure(counts: np.ndarray, path: Path) -> None:
    # `counts` is the post-rejection surviving point count per pixel
    # (project_to_range_image's return_counts output): constant at the
    # oversample arrival rate except where outlier rejection actually
    # dropped one or more points, which clusters near scene edges where
    # a pixel's raw samples straddle a depth discontinuity.
    occupied = counts[counts > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    max_count = int(occupied.max()) if occupied.size else 0
    ax.hist(occupied, bins=np.arange(0.5, max_count + 1.5, 1), color="tab:green")
    ax.set_xlabel("points surviving outlier rejection, aggregated into one pixel")
    ax.set_ylabel("number of pixels")
    ax.set_title("Per-pixel occupancy after outlier rejection")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_normals_figure(normals: np.ndarray, path: Path) -> None:
    # Standard normal-map convention: each unit XYZ component maps from
    # [-1, 1] to [0, 1] for RGB display. NaN (undefined - the pixel or a
    # neighbor used in its gradient was empty) maps to black via
    # nan_to_num, matching the "black = empty/undefined" convention
    # already used by the range image figure.
    rgb = np.nan_to_num((normals + 1.0) / 2.0, nan=0.0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(rgb, aspect="auto")
    ax.set_title("Estimated surface normals (RGB = XYZ mapped to [0,1], black = undefined)")
    ax.set_xlabel("column (azimuth)")
    ax.set_ylabel("row (elevation)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(
    output_dir: str = "output",
    width: int = 180,
    height: int = 64,
    h_fov: tuple[float, float] = DEFAULT_H_FOV,
    v_fov: tuple[float, float] = DEFAULT_V_FOV,
    oversample: int = 4,
    noise_sigma: float = 0.03,
    outlier_fraction: float = 0.04,
    k: float = 3.5,
    seed: int | None = 0,
) -> list[str]:
    """Run the full pipeline and save the five demo figures.

    Returns the list of saved figure paths (as strings), in order.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    points = generate_synthetic_scene(
        width,
        height,
        h_fov=h_fov,
        v_fov=v_fov,
        oversample=oversample,
        noise_sigma=noise_sigma,
        outlier_fraction=outlier_fraction,
        seed=seed,
    )

    range_image_with, counts = project_to_range_image(
        points, width, height, h_fov, v_fov, k=k, return_counts=True
    )
    range_image_without = project_to_range_image(points, width, height, h_fov, v_fov, k=None)
    reconstructed = reconstruct_point_cloud(range_image_with, width, height, h_fov, v_fov)
    normals = normals_channel(range_image_with, counts, h_fov, v_fov)

    saved_paths = []

    path1 = out_dir / "01_point_cloud.png"
    _save_point_cloud_figure(points, path1)
    saved_paths.append(path1)

    path2 = out_dir / "02_range_image_comparison.png"
    _save_range_image_comparison_figure(range_image_without, range_image_with, path2)
    saved_paths.append(path2)

    path3 = out_dir / "03_reconstruction_comparison.png"
    _save_reconstruction_comparison_figure(points, reconstructed, path3)
    saved_paths.append(path3)

    path4 = out_dir / "04_occupancy_histogram.png"
    _save_occupancy_histogram_figure(counts, path4)
    saved_paths.append(path4)

    path5 = out_dir / "05_normals.png"
    _save_normals_figure(normals, path5)
    saved_paths.append(path5)

    return [str(p) for p in saved_paths]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--width", type=int, default=180)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--oversample", type=int, default=4)
    parser.add_argument("--noise-sigma", type=float, default=0.03)
    parser.add_argument("--outlier-fraction", type=float, default=0.04)
    parser.add_argument("--k", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    paths = main(
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        oversample=args.oversample,
        noise_sigma=args.noise_sigma,
        outlier_fraction=args.outlier_fraction,
        k=args.k,
        seed=args.seed,
    )
    print("Saved figures:")
    for p in paths:
        print(f"  {p}")
