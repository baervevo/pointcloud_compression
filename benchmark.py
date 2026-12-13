"""Benchmark: how long the point cloud -> range image conversion takes,
and how long the learned latent's entropy coding takes.

Times the two expensive range-image steps independently - synthetic
scene generation (ray-casting) and projection (per-pixel median + MAD
outlier rejection) - across a few resolution presets, so the cost of
each stage and how it scales with resolution/oversampling is visible.

Also times `rangeimage.entropy_coding`'s `encode`/`decode` on real model
latents at increasing batch size: that coder is a non-renormalizing,
whole-message arithmetic coder (see its module docstring) whose cost
grows roughly with the symbol count squared, which is easy to not
notice until it quietly turns a 10-minute training run into an
hours-long one (see `train.py`'s history). Run this first to see that
scaling before it surprises you somewhere else.

Usage: ``python benchmark.py [--repeats 3] [--entropy-batch-sizes 1 2 4 8]``
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch
import tqdm

from model.rangeimage_autoencoder import RangeImageAutoencoder
from rangeimage.entropy_coding import build_histogram, decode, encode, quantize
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


@dataclass
class EntropyCodingBenchmarkResult:
    label: str
    n_symbols: int
    n_distinct_symbols: int
    encode_seconds: float
    decode_seconds: float
    encoded_bytes: int
    lossless_verified: bool


def run_entropy_coding_benchmark(
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8),
    width: int = 180,
    height: int = 64,
    latent_channels: int = 8,
    step: float = 0.1,
    repeats: int = 1,
    seed: int = 0,
) -> list[EntropyCodingBenchmarkResult]:
    """Time `encode`/`decode` on a real (untrained, random-input) model
    latent at increasing batch size.

    `repeats` defaults to 1, unlike `run_benchmark`'s point-cloud
    presets: `encode`/`decode`'s cost grows roughly quadratically with
    symbol count, so repeating the largest `batch_sizes` preset several
    times (as the point-cloud benchmark does to denoise timings) adds up
    fast for little benefit here - run-to-run variance matters much less
    than the scaling trend across presets.
    """
    torch.manual_seed(seed)
    model = RangeImageAutoencoder(in_channels=5, latent_channels=latent_channels)
    model.eval()

    results = []
    for batch_size in tqdm.tqdm(batch_sizes, desc="Entropy coding batch sizes"):
        x = torch.randn(batch_size, 5, height, width)
        with torch.no_grad():
            _, latent = model(x)
        symbols = quantize(latent, step=step)
        histogram = build_histogram(symbols)

        encode_seconds, encoded = _time_it(
            lambda s=symbols, h=histogram: encode(s, h), repeats
        )
        decode_seconds, decoded = _time_it(
            lambda e=encoded, h=histogram, n=len(symbols): decode(e, h, n), repeats
        )

        results.append(
            EntropyCodingBenchmarkResult(
                label=f"batch={batch_size}",
                n_symbols=len(symbols),
                n_distinct_symbols=len(histogram),
                encode_seconds=encode_seconds,
                decode_seconds=decode_seconds,
                encoded_bytes=len(encoded),
                lossless_verified=list(decoded) == symbols.tolist(),
            )
        )
    return results


def _print_entropy_coding_table(results: list[EntropyCodingBenchmarkResult]) -> None:
    header = (
        f"{'preset':<10} {'symbols':>9} {'distinct':>9} "
        f"{'encode (s)':>11} {'decode (s)':>11} {'bytes':>8} {'lossless':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.label:<10} {r.n_symbols:>9} {r.n_distinct_symbols:>9} "
            f"{r.encode_seconds:>11.4f} {r.decode_seconds:>11.4f} {r.encoded_bytes:>8} "
            f"{str(r.lossless_verified):>9}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed runs per preset; best of N is reported"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--entropy-batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="model-input batch sizes to derive entropy-coding latents from",
    )
    parser.add_argument(
        "--entropy-latent-channels", type=int, default=8, help="autoencoder latent channel count"
    )
    parser.add_argument(
        "--entropy-step", type=float, default=0.1, help="quantization step for entropy coding"
    )
    parser.add_argument(
        "--entropy-repeats",
        type=int,
        default=1,
        help="timed encode/decode runs per batch size; best of N is reported",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    results = run_benchmark(repeats=args.repeats, seed=args.seed)
    print("Point cloud -> range image conversion:")
    _print_table(results)

    print()
    entropy_results = run_entropy_coding_benchmark(
        batch_sizes=tuple(args.entropy_batch_sizes),
        latent_channels=args.entropy_latent_channels,
        step=args.entropy_step,
        repeats=args.entropy_repeats,
        seed=args.seed,
    )
    print("Entropy coding (encode/decode) on real model latents:")
    _print_entropy_coding_table(entropy_results)
