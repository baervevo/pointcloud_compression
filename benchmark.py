"""Benchmark: how long the point cloud -> range image conversion takes.

Times the two expensive steps independently - synthetic scene generation
(ray-casting) and projection (per-pixel median + MAD outlier rejection) -
across a few resolution presets, so the cost of each stage and how it
scales with resolution/oversampling is visible.

Usage: ``python benchmark.py [--repeats 3]``
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import tqdm

from rangeimage.projection import project_to_range_image
from rangeimage.synthetic import generate_synthetic_scene

# (label, width, height, oversample)
DEFAULT_PRESETS = (
    ("small (demo-scale)", 180, 64, 4),
    ("medium", 360, 64, 4),
    ("high-res azimuth", 1024, 64, 4),
    ("low oversample", 180, 64, 2),
)


@dataclass
class BenchmarkResult:
    label: str
    width: int
    height: int
    oversample: int
    n_points: int
    generate_seconds: float
    project_seconds: float


def _time_it(fn, repeats: int) -> tuple[float, object]:
    """Best-of-`repeats` wall-clock time for `fn()`, plus its last result."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
    return best, result


def run_benchmark(
    presets=DEFAULT_PRESETS, repeats: int = 3, seed: int | None = 0
) -> list[BenchmarkResult]:
    """Time scene generation and projection for each (width, height, oversample) preset.

    Returns one `BenchmarkResult` per preset, each timing the best of
    `repeats` runs (to reduce noise from scheduling/cache effects).
    """
    results = []
    for label, width, height, oversample in tqdm.tqdm(presets, desc="Benchmark presets"):
        generate_seconds, points = _time_it(
            lambda w=width, h=height, o=oversample: generate_synthetic_scene(
                w, h, oversample=o, seed=seed
            ),
            repeats,
        )
        project_seconds, _ = _time_it(
            lambda p=points, w=width, h=height: project_to_range_image(p, w, h),
            repeats,
        )
        results.append(
            BenchmarkResult(
                label=label,
                width=width,
                height=height,
                oversample=oversample,
                n_points=len(points),
                generate_seconds=generate_seconds,
                project_seconds=project_seconds,
            )
        )
    return results


def _print_table(results: list[BenchmarkResult]) -> None:
    header = (
        f"{'preset':<20} {'width':>6} {'height':>7} {'oversample':>11} "
        f"{'points':>9} {'generate (s)':>13} {'project (s)':>12} {'total (s)':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        total = r.generate_seconds + r.project_seconds
        print(
            f"{r.label:<20} {r.width:>6} {r.height:>7} {r.oversample:>11} "
            f"{r.n_points:>9} {r.generate_seconds:>13.4f} {r.project_seconds:>12.4f} "
            f"{total:>10.4f}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed runs per preset; best of N is reported"
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results = run_benchmark(repeats=args.repeats, seed=args.seed)
    _print_table(results)
