# Terrain Data Quality Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix two confirmed terrain training-data quality problems: enclosed-world paths (`lava_tube`, `airlock`) that drive over the outside of the structure instead of through it, and training images wasting ~75% of their rows on a permanently-empty upward FOV.

**Architecture:** `generate_rover_path` gains an interior-point grid search (ground + nearby-ceiling test) that supersedes the straight-line fallback whenever it finds any points, and falls back to the straight line unchanged otherwise (so the three open worlds are untouched). `TerrainRangeImageDataset` gains a `v_fov` parameter, defaulting to the empirically-verified informative band, that it threads through to `cast_terrain_scan`; `cast_terrain_scan`'s own default (the full real sensor FOV) is untouched.

**Tech Stack:** Python, numpy, trimesh/Embree (existing).

**Spec:** `docs/superpowers/specs/2026-12-05-terrain-data-fixes-design.md`

## Global Constraints

- No new dependencies.
- `cast_terrain_scan`'s default `v_fov` stays `LIVOX_MID360_V_FOV` (the
  full real sensor spec) - only `TerrainRangeImageDataset` narrows it
  (spec Decided/Non-goals).
- Interior test: cast one ray straight up from
  `(x, y, ground_height(...) + 0.1)`; a hit within
  `max_ceiling_height = 5.0` counts as interior (spec Decided, verified:
  real interior ceilings at 1.57m/1.84m, every open-field point tested
  has no hit at all).
- Interior grid-search resolution: `min(step / 4, 0.5)` in both x and y
  over the mesh's bbox (spec "left to the builder", verified: finds
  45-52 points for the two enclosed worlds at this resolution, 0 for an
  open world, ~1.6s for the largest bbox tested).
- `TerrainRangeImageDataset`'s new default: `v_fov: tuple[float, float]
  = (-7.0, 15.0)` (spec Decided, verified: real max hit elevation across
  the three open worlds is 12.9 degrees).

## Review Focus

- `generate_rover_path` silently keeps using the straight line for
  `lava_tube`/`airlock` if the interior-point dispatch logic has an
  off-by-one or wrong-condition bug - a reasonable person who approved
  "find an actual interior path" expects those two worlds' paths to
  actually change, not silently stay broken.
- The interior test wrongly classifying a genuinely open-field point as
  "interior" (e.g. a tree canopy or overhang within 5m) - the Review
  Focus item the spec itself flags as "verified... but" is worth a
  second real-world check during implementation, not just trusting the
  four points already sampled in the design doc.
- Greedy nearest-neighbor chaining producing a degenerate path (e.g. a
  single-point "path", or a path that jumps back and forth with no
  net progress) for a sparse or oddly-shaped interior point set - a
  reasonable person expects a short but real path, not an empty or
  one-waypoint "drive."
- `TerrainRangeImageDataset`'s narrower default `v_fov` silently
  changing `generate_terrain_data.py`'s or any direct `cast_terrain_scan`
  caller's behavior - the spec's whole point is that only the dataset
  narrows, not the sensor-spec default.
- Running the test suite on a machine without `~/git/core/gazebo_simulation`
  still passing (skipped, not failed) - same requirement as the
  original terrain plan, easy to forget on a second pass.

---

### Task 1: Interior-point path generation for enclosed worlds

**Files:**
- Modify: `rangeimage/terrain.py`
- Modify: `tests/test_terrain.py`

**Interfaces:**
- Consumes: `ground_height`, `ROVER_LIDAR_HEIGHT` (existing).
- Produces:
  - `_is_interior_point(mesh: trimesh.Trimesh, x: float, y: float,
    ground_z: float, max_ceiling_height: float = 5.0) -> bool`.
  - `_find_interior_points(mesh: trimesh.Trimesh, step: float) ->
    list[tuple[float, float, float]]` - each tuple `(x, y, ground_z)`;
    grid-samples the mesh's XY bbox at `min(step / 4, 0.5)` resolution,
    keeps points with a walkable floor (`ground_height` not `None`) and
    `_is_interior_point(...)` true.
  - `_order_by_nearest_neighbor(points: list[tuple[float, float,
    float]]) -> list[tuple[float, float, float]]` - greedy chain
    starting from the point closest to `(0, 0)`.
  - `generate_rover_path` (modified, same signature as before): for
    every world except `arc2026`, first tries `_find_interior_points`;
    if non-empty, orders them and builds `(x, y, yaw_deg)` triples
    (yaw = heading to the next point in the chain, same convention as
    the polygon case) from the ordered points instead of the straight
    line; falls back to today's straight-line behavior only when
    `_find_interior_points` returns empty.

- [ ] **Step 1: Write the failing tests**

```python
def test_lava_tube_path_goes_through_the_tube_not_over_it():
    mesh = load_terrain_mesh("lava_tube")
    path = generate_rover_path("lava_tube", mesh, step=2.0)
    assert len(path) >= 2
    # every waypoint's ground height (z minus ROVER_LIDAR_HEIGHT) must be
    # well below the rock's outer surface height (~1.2m, confirmed via
    # mesh.bounds[1][2] == 1.423955) - the straight-line bug put every
    # waypoint ABOVE that line instead.
    for x, y, z, yaw_deg in path:
        ground_z = z - ROVER_LIDAR_HEIGHT
        assert ground_z < 0.5


def test_airlock_path_stays_inside_the_structure():
    mesh = load_terrain_mesh("airlock")
    path = generate_rover_path("airlock", mesh, step=2.0)
    assert len(path) >= 2


def test_open_world_path_is_unaffected_by_the_interior_search():
    # erc2026 has no enclosed interior at all: _find_interior_points
    # must return empty, and the path must be the same straight line as
    # before (regression guard for the existing Task 2 behavior).
    mesh = load_terrain_mesh("erc2026")
    path = generate_rover_path("erc2026", mesh, step=2.0)
    assert len(path) > 5
    for x, y, z, yaw_deg in path:
        assert z > 0.0
        assert yaw_deg in (0.0, 90.0)


def test_is_interior_point_rejects_open_field_and_accepts_known_cave_point():
    from rangeimage.terrain import _is_interior_point

    lava_tube = load_terrain_mesh("lava_tube")
    interior_ground_z = ground_height(lava_tube, 0.53, -1.3)
    assert _is_interior_point(lava_tube, 0.53, -1.3, interior_ground_z)

    erc2026 = load_terrain_mesh("erc2026")
    open_ground_z = ground_height(erc2026, 0.0, 0.0)
    assert not _is_interior_point(erc2026, 0.0, 0.0, open_ground_z)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_terrain.py -v -k "lava_tube_path or airlock_path or open_world_path or is_interior_point"`
Expected: FAIL (`AttributeError`/`ImportError` for `_is_interior_point`,
or the two enclosed-world assertions failing against today's
straight-line behavior)

- [ ] **Step 3: Implement in `rangeimage/terrain.py`**

`_is_interior_point`: cast one ray from
`(x, y, ground_z + 0.1)` straight up (`[0, 0, 1]`) via
`mesh.ray.intersects_location(..., multiple_hits=False)`; true iff a hit
exists and `hit_z - ground_z <= max_ceiling_height`.

`_find_interior_points`: build the x/y grid at `min(step / 4, 0.5)`
spacing over `mesh.bounds`'s XY range (same pattern as
`_straight_line_across_footprint`'s bbox read); for each candidate,
`ground_height(...)`, skip if `None`, else check
`_is_interior_point(...)`.

`_order_by_nearest_neighbor`: standard greedy chain (start from the
point nearest the origin, repeatedly pick the nearest remaining point);
`len(points) <= ~60` here, O(n^2) is fine, no new helper library needed.

`generate_rover_path`: keep the `arc2026` branch exactly as-is; for
every other world, call `_find_interior_points(mesh, step)` first - if
it returns points, order them and build `(x, y, yaw_deg)` the same way
`_resample_closed_polygon` computes yaw (heading from each point to the
next, last point's yaw repeats the previous segment's or points to
itself if there's only one); if it returns empty, fall through to the
existing `_straight_line_across_footprint` call unchanged.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_terrain.py -v`
Expected: PASS (all terrain tests, or SKIPPED if the external repo is
absent)

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add rangeimage/terrain.py tests/test_terrain.py
git commit -m "Fix enclosed-world driving paths: find actual interior waypoints instead of the straight-line-over-the-roof fallback"
```

---

### Task 2: Training-time vertical FOV crop

**Files:**
- Modify: `rangeimage/terrain_dataset.py`
- Modify: `tests/test_terrain_dataset.py`

**Interfaces:**
- Consumes: `cast_terrain_scan`'s `v_fov` parameter (existing).
- Produces: `TerrainRangeImageDataset.__init__` gains
  `v_fov: tuple[float, float] = (-7.0, 15.0)`, threaded into its
  `cast_terrain_scan(...)` call in place of the current
  `LIVOX_MID360_V_FOV` literal, and also passed to
  `build_multichannel_image(...)`'s `v_fov` argument (both must agree,
  same as today's `LIVOX_MID360_H_FOV`/`LIVOX_MID360_V_FOV` pairing).

- [ ] **Step 1: Write the failing test**

```python
def test_terrain_dataset_default_v_fov_is_cropped_not_the_full_sensor_spec():
    from rangeimage.terrain import LIVOX_MID360_V_FOV

    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert dataset.v_fov == (-7.0, 15.0)
    assert dataset.v_fov != LIVOX_MID360_V_FOV


def test_terrain_dataset_v_fov_is_overridable():
    from rangeimage.terrain import LIVOX_MID360_V_FOV

    dataset = TerrainRangeImageDataset(
        worlds=("erc2026",), width=80, height=16, v_fov=LIVOX_MID360_V_FOV
    )
    sample = dataset[0]
    assert sample.shape == (5, 16, 80)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_terrain_dataset.py -v -k v_fov`
Expected: FAIL (`AttributeError`/`TypeError` - no `v_fov` attribute or
constructor argument yet)

- [ ] **Step 3: Implement in `rangeimage/terrain_dataset.py`**

Add the `v_fov` parameter (default `(-7.0, 15.0)`), store it as
`self.v_fov`, pass it as `cast_terrain_scan`'s `v_fov=self.v_fov` and
`build_multichannel_image`'s `v_fov` argument in `__getitem__` (both
currently hardcode `LIVOX_MID360_V_FOV`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_terrain_dataset.py -v`
Expected: PASS (or SKIPPED if the external repo is absent)

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add rangeimage/terrain_dataset.py tests/test_terrain_dataset.py
git commit -m "Crop TerrainRangeImageDataset's default vertical FOV to the informative band"
```
