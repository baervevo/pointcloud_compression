# Multichannel Image Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `rangeimage/channels.py`, exposing `build_multichannel_image(points, width, height, ...) -> (H, W, C)` that stacks named, image-space channels (range, occupancy now; normals later) in caller-specified order, without changing `project_to_range_image`.

**Architecture:** A channel is a plain function `(range_image, counts) -> (H, W) ndarray`, operating only on `project_to_range_image`'s existing outputs (no per-point access, no re-projection). A small name -> function registry looks channels up; `build_multichannel_image` projects once, resolves each requested channel name through the registry, and stacks the results with `np.stack(..., axis=-1)` in the exact order requested.

**Tech Stack:** Python, numpy (no new dependencies).

**Spec:** `docs/superpowers/specs/2026-12-05-multichannel-image-design.md`

## Global Constraints

- Numpy only - no new dependencies (spec Constraints).
- Output tensor is a single float dtype; occupancy is represented as
  0.0/1.0, not a separate bool array (spec Constraints).
- Channel order in the output must always match the order of the
  `channels` argument the caller passed (spec Anti-goals).
- `occupancy_channel(range_image, counts) -> ndarray` is exactly
  `(~np.isnan(range_image)).astype(float)` (spec Decided).

## Review Focus

- Unknown channel name in `channels=(...)`: a reasonable caller expects
  a clear error (e.g. `ValueError` naming the bad channel), not a
  silent `KeyError` traceback or garbage output.
- Empty `points` input (shape `(0, 3)`): `project_to_range_image`
  already returns an all-NaN range image for this; `build_multichannel_image`
  must still return a correctly-shaped `(H, W, C)` tensor (occupancy
  all 0.0), not crash.
- Requesting channels in non-default order (e.g. `("occupancy",
  "range")`): output channel 0 must be occupancy, not range - this is
  the anti-goal's "no silent reordering" requirement, and the most
  likely thing a careless stacking implementation (e.g. one that
  always puts range first regardless of the argument) gets wrong.
- Requesting a single channel (e.g. `channels=("occupancy",)`): output
  must still be 3-D, shape `(H, W, 1)`, not squeezed to `(H, W)`.
- Requesting `"occupancy"` without `"range"` in the output: occupancy
  must still be computed correctly (it depends on the internally
  computed range image regardless of whether `"range"` itself is also
  requested as an output channel).

---

### Task 1: Channel registry and `build_multichannel_image`

**Files:**
- Create: `rangeimage/channels.py`
- Test: `tests/test_channels.py`

**Interfaces:**
- Consumes: `project_to_range_image(points, width, height, h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV, k=3.5, return_counts=False)` and `DEFAULT_H_FOV`, `DEFAULT_V_FOV` from `rangeimage.projection` (existing; `return_counts=True` returns `(range_image, counts)`, both `(height, width)` ndarrays).
- Produces (for any future task/channel to build on):
  - `occupancy_channel(range_image: np.ndarray, counts: np.ndarray) -> np.ndarray`, shape `(height, width)`, dtype float, values 0.0/1.0.
  - `CHANNELS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]` - name -> channel function. Does not include `"range"` (handled specially, see Step 3).
  - `build_multichannel_image(points, width, height, h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV, k=3.5, channels=("range", "occupancy")) -> np.ndarray`, shape `(height, width, len(channels))`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest

from rangeimage.channels import build_multichannel_image, occupancy_channel
from rangeimage.projection import DEFAULT_H_FOV, DEFAULT_V_FOV, project_to_range_image
from rangeimage.geometry import azimuth_elevation_for_pixel

WIDTH, HEIGHT = 36, 16


def _point_at_pixel(row, col, range_val):
    az, el = azimuth_elevation_for_pixel(
        np.array([row]), np.array([col]), WIDTH, HEIGHT, DEFAULT_H_FOV, DEFAULT_V_FOV
    )
    az_r, el_r = np.radians(az[0]), np.radians(el[0])
    return [
        range_val * np.cos(el_r) * np.cos(az_r),
        range_val * np.cos(el_r) * np.sin(az_r),
        range_val * np.sin(el_r),
    ]


def test_occupancy_channel_marks_filled_and_empty_pixels():
    image, counts = project_to_range_image(
        np.array([_point_at_pixel(5, 10, 12.0)]), WIDTH, HEIGHT, return_counts=True
    )
    occ = occupancy_channel(image, counts)
    assert occ[5, 10] == 1.0
    assert occ[0, 0] == 0.0
    assert occ.dtype == np.float64


def test_build_multichannel_image_default_shape_and_values():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(points, WIDTH, HEIGHT)
    assert tensor.shape == (HEIGHT, WIDTH, 2)
    assert np.isclose(tensor[5, 10, 0], 12.0)
    assert tensor[5, 10, 1] == 1.0
    assert tensor[0, 0, 1] == 0.0


def test_build_multichannel_image_respects_requested_channel_order():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(points, WIDTH, HEIGHT, channels=("occupancy", "range"))
    assert tensor[5, 10, 0] == 1.0
    assert np.isclose(tensor[5, 10, 1], 12.0)


def test_build_multichannel_image_single_channel_stays_3d():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(points, WIDTH, HEIGHT, channels=("occupancy",))
    assert tensor.shape == (HEIGHT, WIDTH, 1)
    assert tensor[5, 10, 0] == 1.0


def test_build_multichannel_image_empty_points_all_unoccupied():
    tensor = build_multichannel_image(np.zeros((0, 3)), WIDTH, HEIGHT)
    assert tensor.shape == (HEIGHT, WIDTH, 2)
    assert np.all(tensor[:, :, 1] == 0.0)
    assert np.all(np.isnan(tensor[:, :, 0]))


def test_build_multichannel_image_rejects_unknown_channel():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    with pytest.raises(ValueError, match="nonsense"):
        build_multichannel_image(points, WIDTH, HEIGHT, channels=("nonsense",))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_channels.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rangeimage.channels'`

- [ ] **Step 3: Implement `rangeimage/channels.py`**

Define `occupancy_channel(range_image, counts) -> np.ndarray` per the
Interfaces block above (`counts` is unused by this particular channel
but kept in the signature so every channel - including a future
normals one - shares one call shape). Define `CHANNELS` as a dict with
one entry, `"occupancy"`. Implement `build_multichannel_image`: call
`project_to_range_image(points, width, height, h_fov, v_fov, k,
return_counts=True)` once; for each name in `channels`, produce its
`(H, W)` array - `range_image` itself when the name is `"range"`,
otherwise `CHANNELS[name](range_image, counts)`, raising
`ValueError(f"unknown channel: {name!r}")` for any name not `"range"`
and not in `CHANNELS`; `np.stack` the resulting list along a new last
axis.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_channels.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: PASS, all tests (existing + new) green

- [ ] **Step 6: Commit**

```bash
git add rangeimage/channels.py tests/test_channels.py
git commit -m "Add build_multichannel_image: range + occupancy channel framework"
```
