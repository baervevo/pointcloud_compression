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
- (Task 2) Azimuth wraparound at the column seam: a normal at column 0
  or the last column must use its circular neighbor (column `width-1`
  or `0`) for the horizontal tangent, not clamp or treat the array as
  flat - the standard way to get this wrong is a non-circular
  `vertices[:, 1:] - vertices[:, :-1]`-style difference that silently
  produces NaN or a wrong normal exactly at the seam, the one place a
  flat-array stencil and a circular one disagree.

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

---

### Task 2: Gradient-based normals channel

**Ruling (widens Task 1's interface):** normals are a per-pixel 3-vector,
not a scalar like range/occupancy, and computing them needs the pixel
grid's angular FOV (to reconstruct neighboring pixels' 3D positions),
which Task 1's channel signature `(range_image, counts)` doesn't carry.
Both the channel signature and the stacking logic widen here:
- Channel signature becomes `(range_image, counts, h_fov, v_fov) ->
  ndarray`, where the ndarray is `(H, W)` for a scalar channel or
  `(H, W, k)` for a k-component vector channel. `occupancy_channel`
  gains the two new params (accepted, unused - "every channel shares
  one call shape" from Task 1's own docstring already anticipated this).
- `build_multichannel_image` normalizes every channel's result to have
  a trailing axis (`layer[..., None]` when `layer.ndim == 2`) and
  `np.concatenate`s along it instead of `np.stack`-ing - this is a
  strict generalization: for an all-scalar request it produces the
  exact same array Task 1's `np.stack` did.

**The algorithm (verified analytically, not just unit-tested - see
Review Focus):** build the dense per-pixel 3D position ("vertex map")
from the range image; take a central difference between the pixels one
column either side (circular - azimuth wraps at the edge, same as the
rest of this codebase) for the horizontal tangent, and a central
difference (one-sided at the top/bottom border rows - elevation does
*not* wrap) between the pixels one row either side for the vertical
tangent; the surface normal is the (normalized) cross product of the
two tangents, oriented to face back toward the sensor. For an affine
(locally flat) surface this recovers the true normal exactly, at any
pixel including the border rows, because a finite difference of an
affine function has zero discretization error regardless of stencil -
this is why the tests below assert near-machine-precision equality
rather than a loose tolerance.

**Files:**
- Create/Modify: `rangeimage/reconstruction.py` - add
  `reconstruct_vertex_map`; refactor `reconstruct_point_cloud` to use it
  (same output, now expressed as a filter over the dense map).
- Modify: `rangeimage/channels.py` - widen the channel signature, add
  `normals_channel`, register it, generalize the stacking.
- Modify: `tests/test_channels.py` - update the two existing call sites
  for the new channel signature; add the normals tests below.
- Test: `tests/test_reconstruction.py` - add the vertex-map test below.

**Interfaces:**
- Consumes: `azimuth_elevation_for_pixel` from `rangeimage.geometry`
  (existing); Task 1's `CHANNELS`, `build_multichannel_image`,
  `occupancy_channel` (signatures change in place, callers inside this
  repo are the only callers so far).
- Produces:
  - `reconstruct_vertex_map(range_image, width, height,
    h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV) -> np.ndarray`, shape
    `(height, width, 3)`, NaN at every row/col where `range_image` is
    NaN.
  - `normals_channel(range_image, counts, h_fov, v_fov) -> np.ndarray`,
    shape `(height, width, 3)`, unit vectors oriented toward the
    sensor, NaN wherever the pixel or either neighbor used in its
    tangent computation is NaN.
  - `CHANNELS["normals"]` registered.

- [ ] **Step 1: Write the failing tests**

```python
# --- tests/test_reconstruction.py additions ---

def test_reconstruct_vertex_map_matches_sparse_reconstruction():
    image = np.full((HEIGHT, WIDTH), np.nan)
    image[5, 10] = 12.0
    image[3, 20] = 8.0
    from rangeimage.reconstruction import reconstruct_vertex_map
    vmap = reconstruct_vertex_map(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert vmap.shape == (HEIGHT, WIDTH, 3)
    assert np.all(np.isnan(vmap[0, 0]))
    sparse = reconstruct_point_cloud(image, WIDTH, HEIGHT, H_FOV, V_FOV)
    assert np.allclose(vmap[5, 10], sparse[0], atol=1e-9) or np.allclose(vmap[5, 10], sparse[1], atol=1e-9)
```

```python
# --- tests/test_channels.py additions ---

from rangeimage.channels import normals_channel  # add to existing import line

def _wall_range_image(width, height, wall_x, h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV):
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    az, el = azimuth_elevation_for_pixel(rows, cols, width, height, h_fov, v_fov)
    az_r, el_r = np.radians(az), np.radians(el)
    cos_az_el = np.cos(el_r) * np.cos(az_r)
    image = np.full((height, width), np.nan)
    facing = cos_az_el > 0.3
    image[facing] = wall_x / cos_az_el[facing]
    image[image > 50.0] = np.nan
    return image


def _floor_range_image(width, height, floor_z, h_fov=DEFAULT_H_FOV, v_fov=DEFAULT_V_FOV):
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    az, el = azimuth_elevation_for_pixel(rows, cols, width, height, h_fov, v_fov)
    sin_el = np.sin(np.radians(el))
    image = np.full((height, width), np.nan)
    facing = sin_el < -0.1
    image[facing] = floor_z / sin_el[facing]
    image[image > 50.0] = np.nan
    return image


def test_occupancy_channel_marks_filled_and_empty_pixels():
    # (existing test, updated for the widened signature)
    image, counts = project_to_range_image(
        np.array([_point_at_pixel(5, 10, 12.0)]), WIDTH, HEIGHT, return_counts=True
    )
    occ = occupancy_channel(image, counts, DEFAULT_H_FOV, DEFAULT_V_FOV)
    assert occ[5, 10] == 1.0
    assert occ[0, 0] == 0.0
    assert occ.dtype == np.float64


def test_normals_channel_matches_known_flat_wall_normal():
    width, height = 72, 16
    image = _wall_range_image(width, height, wall_x=10.0)
    normals = normals_channel(image, np.zeros_like(image), DEFAULT_H_FOV, DEFAULT_V_FOV)
    assert normals.shape == (height, width, 3)
    valid = ~np.isnan(normals).any(axis=-1)
    assert valid.sum() > 100
    assert np.allclose(normals[valid], [-1.0, 0.0, 0.0], atol=1e-6)


def test_normals_channel_matches_known_floor_normal():
    width, height = 72, 16
    image = _floor_range_image(width, height, floor_z=-1.8)
    normals = normals_channel(image, np.zeros_like(image), DEFAULT_H_FOV, DEFAULT_V_FOV)
    valid = ~np.isnan(normals).any(axis=-1)
    assert valid.sum() > 100
    assert np.allclose(normals[valid], [0.0, 0.0, 1.0], atol=1e-6)


def test_normals_channel_is_nan_where_a_neighbor_is_missing():
    width, height = 72, 16
    image = _wall_range_image(width, height, wall_x=10.0)
    row, col = 8, 40
    assert not np.isnan(image[row, col])
    broken = image.copy()
    broken[row, col + 1] = np.nan
    normals = normals_channel(broken, np.zeros_like(broken), DEFAULT_H_FOV, DEFAULT_V_FOV)
    assert np.isnan(normals[row, col]).all()


def test_normals_channel_wraps_azimuth_across_the_360_degree_seam():
    # A wall behind the sensor (facing -x) is visible near azimuth
    # +-180 degrees - columns 0 and width-1, the one place a circular
    # and a non-circular horizontal-tangent stencil disagree.
    width, height = 72, 16
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    az, el = azimuth_elevation_for_pixel(rows, cols, width, height, DEFAULT_H_FOV, DEFAULT_V_FOV)
    az_r, el_r = np.radians(az), np.radians(el)
    cos_az_el = np.cos(el_r) * np.cos(az_r)
    image = np.full((height, width), np.nan)
    facing = cos_az_el < -0.3
    image[facing] = -10.0 / cos_az_el[facing]
    image[image > 50.0] = np.nan
    assert not np.isnan(image[:, 0]).all()  # sanity: the seam columns do have data
    assert not np.isnan(image[:, width - 1]).all()

    normals = normals_channel(image, np.zeros_like(image), DEFAULT_H_FOV, DEFAULT_V_FOV)
    valid = ~np.isnan(normals).any(axis=-1)
    assert valid[:, 0].any() and valid[:, width - 1].any()
    assert np.allclose(normals[valid], [1.0, 0.0, 0.0], atol=1e-6)


def test_build_multichannel_image_can_include_normals():
    points = np.array([_point_at_pixel(5, 10, 12.0)])
    tensor = build_multichannel_image(
        points, WIDTH, HEIGHT, channels=("range", "occupancy", "normals")
    )
    assert tensor.shape == (HEIGHT, WIDTH, 5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_reconstruction.py tests/test_channels.py -v`
Expected: FAIL - `reconstruct_vertex_map` and `normals_channel` don't
exist yet; the updated `test_occupancy_channel_marks_filled_and_empty_pixels`
fails with a `TypeError` on the old 2-arg signature.

- [ ] **Step 3: Implement**

`reconstruct_vertex_map` in `rangeimage/reconstruction.py`: build a
full `(height, width)` meshgrid of row/col indices, get bin-center
azimuth/elevation for all of them via `azimuth_elevation_for_pixel`,
and compute XYZ the same way `reconstruct_point_cloud` already does,
but over the whole grid instead of a NaN-filtered subset (NaN in
`range_image` propagates through the multiplication automatically).
Refactor `reconstruct_point_cloud` to call it and index with the
`~np.isnan(range_image)` boolean mask (boolean-mask indexing visits
pixels in the same row-major order `np.nonzero` already did, so this
is not an observable change).

In `rangeimage/channels.py`: widen `occupancy_channel`'s signature
(body unchanged). Implement `normals_channel` per the algorithm above:
`du = np.roll(vertices, -1, axis=1) - np.roll(vertices, 1, axis=1)`;
`dv` built with `vertices[2:] - vertices[:-2]` for interior rows and a
one-sided difference (`vertices[1]-vertices[0]`, `vertices[-1]-vertices[-2]`)
for the first/last row; `normal = np.cross(du, dv)`, normalized
(`np.errstate(invalid="ignore", divide="ignore")` around the divide,
since NaN/0-vector rows are expected and must stay NaN, not warn);
flip any normal whose dot product with its own vertex is positive (so
every normal ends up facing back toward the sensor). Register it as
`CHANNELS["normals"]`. In `build_multichannel_image`, wrap each layer
to 3-D before concatenating as described in the Ruling above.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_reconstruction.py tests/test_channels.py -v`
Expected: PASS

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: PASS, all tests green

- [ ] **Step 6: Commit**

```bash
git add rangeimage/reconstruction.py rangeimage/channels.py tests/test_channels.py tests/test_reconstruction.py
git commit -m "Add gradient-based normals channel"
```
