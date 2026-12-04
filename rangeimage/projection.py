"""Forward transform: 3D points -> 2D range image.

Each output pixel holds the median range of the points whose azimuth/
elevation round to that pixel, after rejecting per-pixel outliers by MAD
(median absolute deviation) thresholding. Points are assigned to the
nearest pixel only (no splatting/interpolation), so the lossy "many
points collapse to one value" effect of the projection stays visible.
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
    order = np.argsort(pixel_id, kind="stable")
    pixel_id_sorted = pixel_id[order]
    ranges_sorted = ranges[order]

    unique_ids, start_idx, group_counts = np.unique(
        pixel_id_sorted, return_index=True, return_counts=True
    )

    for pid, start, count in zip(unique_ids, start_idx, group_counts):
        group = ranges_sorted[start : start + count]
        median = float(np.median(group))
        surviving = count
        if k is not None:
            mad = float(np.median(np.abs(group - median)))
            threshold = k * mad * _MAD_TO_SIGMA
            keep = np.abs(group - median) <= threshold
            if keep.any():
                median = float(np.median(group[keep]))
                surviving = int(np.count_nonzero(keep))

        r, c = divmod(int(pid), width)
        range_image[r, c] = median
        counts[r, c] = surviving

    return (range_image, counts) if return_counts else range_image
