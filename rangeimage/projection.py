"""Forward transform: 3D points -> 2D range image.

Each output pixel holds the median range of the points whose azimuth/
elevation round to that pixel, after rejecting per-pixel outliers by MAD
(median absolute deviation) thresholding. Points are assigned to the
nearest pixel only (no splatting/interpolation), so the lossy "many
points collapse to one value" effect of the projection stays visible.

The per-pixel medians and MAD thresholds are computed without a Python
loop over pixels: a `median()` call's fixed per-call overhead (type and
nan checks, partitioning) dominates its actual work on the small groups
(tens of points) a pixel typically holds, so looping over tens of
thousands of pixels is tens of thousands of such calls. Instead, the
full point array is sorted once (by pixel, then by range) and medians
are read off by position - an O(N log N) vectorized sort instead of
O(num_pixels) Python-level calls, several times faster in practice (see
benchmark.py).
"""

from __future__ import annotations

import numpy as np

from rangeimage.geometry import pixel_for_azimuth_elevation

# Scales MAD to a standard-deviation-equivalent under a normal
# distribution (1 / Phi^-1(3/4)), the usual constant for MAD-based
# robust thresholds.
_MAD_TO_SIGMA = 1.4826

DEFAULT_H_FOV = (-180.0, 180.0)
DEFAULT_V_FOV = (-24.8, 2.0)


def _group_medians(sorted_values: np.ndarray, start: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Median of each contiguous, already-ascending-sorted group.

    `sorted_values[start[i] : start[i] + count[i]]` must be sorted
    ascending for each group `i`; returns one median per group, read off
    by position (the standard odd/even order-statistic formula) rather
    than by re-sorting.
    """
    half = count // 2
    idx_hi = start + half
    idx_lo = np.maximum(start + half - 1, 0)
    is_even = count % 2 == 0
    median_even = (sorted_values[idx_lo] + sorted_values[idx_hi]) / 2.0
    median_odd = sorted_values[idx_hi]
    return np.where(is_even, median_even, median_odd)


def project_to_range_image(
    points: np.ndarray,
    width: int,
    height: int,
    h_fov: tuple[float, float] = DEFAULT_H_FOV,
    v_fov: tuple[float, float] = DEFAULT_V_FOV,
    k: float | None = 3.5,
    return_counts: bool = False,
):
    """Project points to a (height, width) range image.

    `k` is the MAD outlier threshold multiplier (points with
    |range - median| > k * MAD * 1.4826 are dropped before the final
    median is taken); `k=None` disables outlier rejection entirely.
    Empty pixels are NaN. With `return_counts=True`, also returns a
    (height, width) int array of the number of points that *survived*
    outlier rejection at each pixel (equal to the raw arrival count
    when `k=None`, or when a pixel's points all pass the MAD
    threshold). This is what actually fed the reported median, and -
    unlike the raw arrival count, which is constant by construction
    under a fixed oversampled sampling grid - it varies across the
    image wherever rejection did something.
    """
    points = np.asarray(points, dtype=float)
    range_image = np.full((height, width), np.nan, dtype=float)
    counts = np.zeros((height, width), dtype=np.int64)

    if points.size == 0:
        return (range_image, counts) if return_counts else range_image

    ranges = np.linalg.norm(points, axis=1)
    azimuth_deg = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    elevation_deg = np.degrees(
        np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1]))
    )

    row, col, valid = pixel_for_azimuth_elevation(
        azimuth_deg, elevation_deg, width, height, h_fov, v_fov
    )
    valid = valid & (ranges > 0)
    row, col, ranges = row[valid], col[valid], ranges[valid]

    if row.size == 0:
        return (range_image, counts) if return_counts else range_image

    pixel_id = row * width + col

    # Sort by (pixel_id, range): groups contiguous by pixel, each group
    # internally ascending by range, in one pass.
    order = np.lexsort((ranges, pixel_id))
    pixel_id_sorted = pixel_id[order]
    ranges_sorted = ranges[order]
    unique_ids, start_idx, group_counts = np.unique(
        pixel_id_sorted, return_index=True, return_counts=True
    )

    median = _group_medians(ranges_sorted, start_idx, group_counts)
    surviving = group_counts

    if k is not None:
        median_bcast = np.repeat(median, group_counts)
        deviation = np.abs(ranges_sorted - median_bcast)

        # Re-sort within each (already contiguous) pixel group by
        # deviation ascending: group boundaries (start_idx/group_counts)
        # are unchanged, since pixel_id stays the primary sort key.
        dev_order = np.lexsort((deviation, pixel_id_sorted))
        deviation_sorted = deviation[dev_order]
        ranges_by_deviation = ranges_sorted[dev_order]

        mad = _group_medians(deviation_sorted, start_idx, group_counts)
        threshold = k * mad * _MAD_TO_SIGMA
        threshold_bcast = np.repeat(threshold, group_counts)
        # Ascending-by-deviation means "kept" points are exactly a
        # leading prefix of each group - no per-group threshold search.
        keep = deviation_sorted <= threshold_bcast
        kept_counts = np.add.reduceat(keep.astype(np.int64), start_idx)

        # Unreachable in practice (see tests/test_projection.py and the
        # module docstring's robustness argument), but keep every point
        # rather than produce an empty group if rejection ever would.
        empty = kept_counts == 0
        if np.any(empty):
            keep = keep | np.repeat(empty, group_counts)
            kept_counts = np.where(empty, group_counts, kept_counts)
        surviving = kept_counts

        # Re-sort the kept points by (pixel_id, range) to read their
        # median off by position again.
        kept_pixel_id = pixel_id_sorted[dev_order][keep]
        kept_ranges = ranges_by_deviation[keep]
        kept_order = np.lexsort((kept_ranges, kept_pixel_id))
        kept_pixel_id_sorted = kept_pixel_id[kept_order]
        kept_ranges_sorted = kept_ranges[kept_order]
        _, kept_start_idx, kept_group_counts = np.unique(
            kept_pixel_id_sorted, return_index=True, return_counts=True
        )
        median = _group_medians(kept_ranges_sorted, kept_start_idx, kept_group_counts)

    rows, cols = np.divmod(unique_ids, width)
    range_image[rows, cols] = median
    counts[rows, cols] = surviving

    return (range_image, counts) if return_counts else range_image
