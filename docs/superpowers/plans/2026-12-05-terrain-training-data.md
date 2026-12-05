# Terrain-Based Training Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simulate the real Livox Mid-360 driving across the real terrain meshes in `~/git/core/gazebo_simulation`, producing the same `(5, H, W)` tensor shape the synthetic pipeline already does, so it's a drop-in data source for `train.py`.

**Architecture:** `rangeimage/terrain.py` loads a terrain mesh (Embree-backed `trimesh`), finds ground height via a normal-filtered downward ray-cast, builds a driving path per terrain (a real surveyed loop for `arc2026`, a straight line across the footprint otherwise), and casts a Mid-360-spec scan from a pose against the mesh - reusing a shared noise/outlier helper extracted from `rangeimage/synthetic.py` so both scene sources behave identically once rays are cast. `rangeimage/terrain_dataset.py` wraps this the same way `RangeImageDataset` wraps the synthetic scene. A QA script renders sample scans to PNGs.

**Tech Stack:** Python, numpy, `trimesh` + `embreex` + `rtree` (new), PyTorch (existing).

**Spec:** `docs/superpowers/specs/2026-12-05-terrain-training-data-design.md`

## Global Constraints

- New dependencies: `trimesh`, `embreex`, `rtree` (spec Constraints) -
  Embree (`embreex`) is required, not optional: the plain rtree-based
  path is ~220x slower and not viable at the ray counts this needs.
- `gazebo_simulation_root` is a parameter/env var defaulting to
  `~/git/core/gazebo_simulation`, never a hardcoded absolute path in
  library code (spec Anti-goals) - it's an external, user-specific
  repo. Any test that needs the real mesh files skips (not fails) if
  that path doesn't exist on the machine running the suite.
- Sensor spec: `h_fov=(-180,180)`, `v_fov=(-7.0, 52.0)`, `max_range=40.0`,
  default `noise_sigma=0.02` (spec Constraints, matches `sensors.xacro`
  exactly).
- `ROVER_LIDAR_HEIGHT = 1.037684` (spec Constraints; derived from three
  joint z-offsets in `~/git/core/description/urdf/scorpio9.urdf.xacro` -
  comment in code cites the exact joint names/lines).
- Output grid: `width=320, height=64, h_oversample=4, v_oversample=1`
  (spec Decided) - **not** a single shared `oversample` scalar, which
  cannot produce the real 1280x64 raycast grid.
- `ground_height` returns the **lowest** downward-ray hit whose face
  normal points upward, not the first hit (spec Decided) - a first-hit
  rule returns the cave roof, not the floor, for `lava_tube`/`airlock`.

## Review Focus

- The oversample-arithmetic bug the design doc's own first draft had
  (`width*oversample, height*oversample` can't produce 1280x64 from a
  single scalar) silently recurring if a task copies the pattern from
  `generate_synthetic_scene` instead of using independent `h_oversample`/
  `v_oversample` - a reasonable user asking for "the real sensor's exact
  raycast grid" expects exactly 1280x64, not a different shape that
  happens to also work.
- `ground_height` picking the wrong surface (roof instead of floor, or
  any non-walkable surface) for the enclosed terrains - the specific,
  verified bug the normal-filtered-lowest-hit rule exists to fix; a
  reasonable user expects a "ground height" function to return the
  ground, not whatever the ray happens to hit first.
- The `synthetic.py` -> shared-helper refactor silently changing the
  synthetic room's existing behavior (RNG call order, noise/outlier
  values) - a reasonable user who already has a working, tested
  synthetic pipeline expects moving code into a shared helper to change
  nothing observable about it.
- Sensor yaw/orientation transform errors (world-frame ray directions
  built from the wrong rotation, or hit points converted back to
  sensor-relative coordinates incorrectly) - a reasonable user expects
  a scan's points, transformed back to sensor-local frame, to look
  exactly like the synthetic scenes' points do (forward is +x, etc.),
  regardless of which way the virtual rover happens to be facing.
- Running the test suite on a machine without `~/git/core/gazebo_simulation`
  crashing instead of skipping the terrain tests - a reasonable user
  (or CI) without that external, personal repo present expects the
  rest of the suite to still run cleanly.

---

### Task 1: Terrain mesh loading and ground-height detection

**Files:**
- Create: `rangeimage/terrain.py`
- Test: `tests/test_terrain.py`

**Interfaces:**
- Produces:
  - `DEFAULT_GAZEBO_SIMULATION_ROOT: Path`, `TERRAIN_WORLDS: dict[str, str]`
    (world name -> mesh path relative to the root, all 5 worlds),
    `LIVOX_MID360_H_FOV`, `LIVOX_MID360_V_FOV`, `LIVOX_MID360_MAX_RANGE`,
    `ROVER_LIDAR_HEIGHT` (module-level constants, exact values above).
  - `load_terrain_mesh(world: str, gazebo_simulation_root: Path =
    DEFAULT_GAZEBO_SIMULATION_ROOT) -> trimesh.Trimesh` - loaded with
    `trimesh.ray.ray_pyembree.RayMeshIntersector` as its `.ray`.
  - `ground_height(mesh: trimesh.Trimesh, x: float, y: float,
    search_height: float = 200.0) -> float | None`.

- [ ] **Step 1: Write the failing tests**

```python
import math
from pathlib import Path

import pytest

from rangeimage.terrain import (
    DEFAULT_GAZEBO_SIMULATION_ROOT,
    TERRAIN_WORLDS,
    ground_height,
    load_terrain_mesh,
)

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


@requires_gazebo_simulation
@pytest.mark.parametrize("world", list(TERRAIN_WORLDS))
def test_load_terrain_mesh_loads_every_registered_world(world):
    mesh = load_terrain_mesh(world)
    assert mesh.vertices.shape[0] > 0


@requires_gazebo_simulation
def test_ground_height_near_origin_on_open_field():
    mesh = load_terrain_mesh("erc2026")
    height = ground_height(mesh, 0.0, 0.0)
    assert height is not None
    assert math.isclose(height, 0.04, abs_tol=0.1)


@requires_gazebo_simulation
def test_ground_height_finds_cave_floor_not_roof():
    # Regression test for the verified "first hit is the roof" bug:
    # at this x, straight-down hits include the outer rock (~1.42) and
    # the true floor (~-3.92); ground_height must return the floor.
    mesh = load_terrain_mesh("lava_tube")
    height = ground_height(mesh, 0.53, -1.3)
    assert height is not None
    assert height < 0.0


@requires_gazebo_simulation
def test_ground_height_none_far_outside_mesh():
    mesh = load_terrain_mesh("erc2026")
    assert ground_height(mesh, 10_000.0, 10_000.0) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_terrain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rangeimage.terrain'`
(or, if `~/git/core/gazebo_simulation` is absent on the machine running
this, the tests SKIP instead - confirm which, and if it skips, verify
the skip reason prints, then proceed; the module must still exist to
import without error).

- [ ] **Step 3: Implement `rangeimage/terrain.py`**

`TERRAIN_WORLDS` maps each of the 5 world names to its mesh path
relative to the root. All five worlds are a single mesh piece at
identity pose **except** `airlock`, which is two separate files
(`airlock_corridor.obj`, `airlock_dome.obj`) that only form a coherent
structure once positioned at the relative poses their shared
`model.sdf` gives them (`(0, 0, 1.78, 0)` and `(-1.58, -0.99, -0.08,
-90)` respectively, `(x, y, z, yaw_deg)`) - found while implementing
this task: loading either piece alone, or both at their raw file-local
origins, gives a broken/overlapping structure, confirmed by checking
`model.sdf`. So `TERRAIN_WORLDS: dict[str, tuple[tuple[str, tuple[float,
float, float, float]], ...]]` maps each world to a tuple of (relative
path, pose) pieces - one piece at identity for four worlds, two posed
pieces for `airlock`. (Every mesh's *own* internal SDF pose or the
world-inclusion pose that places the whole terrain into one shared
Gazebo world is deliberately **not** applied - nothing in this pipeline
needs different terrains to share one common frame, each is generated
and used independently, so only `airlock`'s inter-piece relative pose,
which actually changes whether the geometry is coherent at all, is
worth reproducing.) `load_terrain_mesh`: load each piece with
`trimesh.load(root / path, force="mesh")`, apply its pose (translate +
rotate about Z by `yaw_deg`) via `mesh.apply_transform(...)`, and
`trimesh.util.concatenate(...)` all of a world's pieces into one mesh;
then set `mesh.ray = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)`
before returning. `ground_height`: ray-cast `(x, y, search_height)`
straight down (`intersects_location` with `multiple_hits=True` or
trimesh's default, whichever actually returns every intersection along
the ray - check against a quick real call, since this is exactly what
the previous first-hit bug got wrong); for each hit, look up its
triangle's face normal (`mesh.face_normals[index_tri]`); keep only hits
whose normal's z-component exceeds `0.5`; return the lowest (minimum z)
kept hit's z-coordinate, or `None` if none qualify or the ray hit
nothing at all.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_terrain.py -v`
Expected: PASS (4 tests, or SKIPPED if the external repo is absent -
either is a correct outcome; a FAIL is not)

- [ ] **Step 5: Commit**

```bash
git add rangeimage/terrain.py tests/test_terrain.py
git commit -m "Add terrain mesh loading and normal-filtered ground-height detection"
```

---

### Task 2: Rover driving path generation

**Files:**
- Modify: `rangeimage/terrain.py`
- Modify: `tests/test_terrain.py`

**Interfaces:**
- Consumes: `load_terrain_mesh`, `ground_height`, `ROVER_LIDAR_HEIGHT`
  (Task 1).
- Produces: `generate_rover_path(world: str, mesh: trimesh.Trimesh, step:
  float = 2.0) -> list[tuple[float, float, float, float]]` - each tuple
  `(x, y, z, yaw_deg)`; `z` already includes `ROVER_LIDAR_HEIGHT`.

- [ ] **Step 1: Write the failing tests**

```python
from rangeimage.terrain import generate_rover_path, load_terrain_mesh


@requires_gazebo_simulation
def test_arc2026_path_is_a_closed_loop_from_the_real_course_boundary():
    mesh = load_terrain_mesh("arc2026")
    path = generate_rover_path("arc2026", mesh, step=2.0)
    assert len(path) > 10
    first, last = path[0], path[-1]
    distance = ((first[0] - last[0]) ** 2 + (first[1] - last[1]) ** 2) ** 0.5
    assert distance < 5.0  # closes back near where it started


@requires_gazebo_simulation
def test_erc2026_path_is_a_straight_line_across_the_footprint():
    mesh = load_terrain_mesh("erc2026")
    path = generate_rover_path("erc2026", mesh, step=2.0)
    assert len(path) > 5
    for x, y, z, yaw_deg in path:
        assert z > 0.0  # ground height (near 0 here) + ROVER_LIDAR_HEIGHT


@requires_gazebo_simulation
def test_generate_rover_path_step_controls_waypoint_count():
    mesh = load_terrain_mesh("erc2026")
    coarse = generate_rover_path("erc2026", mesh, step=10.0)
    fine = generate_rover_path("erc2026", mesh, step=2.0)
    assert len(fine) > len(coarse)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_terrain.py -v -k rover_path`
Expected: FAIL with `ImportError: cannot import name 'generate_rover_path'`
(or SKIPPED if the external repo is absent)

- [ ] **Step 3: Implement `generate_rover_path` in `rangeimage/terrain.py`**

For `world == "arc2026"`: load `fence_area.csv` (same
`gazebo_simulation_root`-relative convention as the mesh paths),
resample its closed polygon at `step`-meter arc-length intervals
(cumulative distance along consecutive vertices, linear interpolation
between the two surrounding original vertices for each resampled
point), yaw = the heading from each point to the next. For every other
world: compute the mesh's XY bounding box, take the longer axis, build
a straight line of points spaced `step` meters apart along it (through
the box's center on the shorter axis), yaw = that axis's direction (0
or 90 degrees as appropriate). In both cases, for each `(x, y)`: call
`ground_height(mesh, x, y)`; if `None`, drop the waypoint; otherwise
append `(x, y, ground_height(...) + ROVER_LIDAR_HEIGHT, yaw_deg)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_terrain.py -v`
Expected: PASS (7 tests total so far, or SKIPPED if the external repo
is absent)

- [ ] **Step 5: Commit**

```bash
git add rangeimage/terrain.py tests/test_terrain.py
git commit -m "Add generate_rover_path: real course loop for arc2026, straight line elsewhere"
```

---

### Task 3: Shared sensor-noise helper and terrain scan casting

**Files:**
- Create: `rangeimage/sensor_noise.py`
- Modify: `rangeimage/synthetic.py` (refactor only, behavior-preserving)
- Modify: `rangeimage/terrain.py`
- Test: `tests/test_sensor_noise.py`
- Modify: `tests/test_terrain.py`

**Interfaces:**
- Produces:
  - `apply_sensor_noise(clean_distances: np.ndarray, directions:
    np.ndarray, rng: np.random.Generator, noise_sigma: float,
    outlier_fraction: float, max_range: float) -> np.ndarray` - returns
    sensor-relative XYZ points (`(M, 3)`, `M <= len(clean_distances)`),
    extracted verbatim from `generate_synthetic_scene`'s existing
    noise/clip/outlier/max_range logic.
  - `cast_terrain_scan(mesh: trimesh.Trimesh, pose: tuple[float, float,
    float, float], width: int, height: int, h_fov=LIVOX_MID360_H_FOV,
    v_fov=LIVOX_MID360_V_FOV, h_oversample: int = 4, v_oversample: int =
    1, noise_sigma: float = 0.02, outlier_fraction: float = 0.03,
    jitter_frac: float = 0.5, max_range: float = LIVOX_MID360_MAX_RANGE,
    seed: int | None = None) -> np.ndarray` - sensor-relative XYZ points,
    same shape convention as `generate_synthetic_scene`'s output.

- [ ] **Step 1: Write the failing tests**

```python
# --- tests/test_sensor_noise.py ---
import numpy as np

from rangeimage.sensor_noise import apply_sensor_noise


def test_apply_sensor_noise_drops_rays_beyond_max_range():
    clean = np.array([5.0, 50.0])
    directions = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rng = np.random.default_rng(0)
    points = apply_sensor_noise(clean, directions, rng, 0.0, 0.0, max_range=10.0)
    assert points.shape == (1, 3)
    assert np.isclose(np.linalg.norm(points[0]), 5.0)


def test_apply_sensor_noise_all_outliers_land_outside_a_normal_band():
    clean = np.full(100, 5.0)
    directions = np.tile([1.0, 0.0, 0.0], (100, 1))
    rng = np.random.default_rng(0)
    points = apply_sensor_noise(clean, directions, rng, 0.0, 1.0, max_range=40.0)
    ranges = np.linalg.norm(points, axis=1)
    assert np.all((ranges < 1.0) | (ranges > 10.0))
```

```python
# --- tests/test_terrain.py additions ---
import numpy as np

from rangeimage.terrain import LIVOX_MID360_H_FOV, LIVOX_MID360_V_FOV, cast_terrain_scan


@requires_gazebo_simulation
def test_cast_terrain_scan_grid_matches_real_sensor_resolution():
    mesh = load_terrain_mesh("erc2026")
    pose = (0.0, 0.0, 1.5, 0.0)
    points = cast_terrain_scan(
        mesh, pose, width=320, height=64, h_oversample=4, v_oversample=1,
        noise_sigma=0.0, outlier_fraction=0.0, seed=0,
    )
    assert points.shape[1] == 3
    assert points.shape[0] <= 320 * 4 * 64 * 1  # 1280 x 64 dense rays


@requires_gazebo_simulation
def test_cast_terrain_scan_respects_yaw_rotation():
    mesh = load_terrain_mesh("erc2026")
    pose_facing_x = (0.0, 0.0, 1.5, 0.0)
    pose_facing_y = (0.0, 0.0, 1.5, 90.0)
    points_x = cast_terrain_scan(
        mesh, pose_facing_x, width=320, height=64,
        noise_sigma=0.0, outlier_fraction=0.0, seed=0,
    )
    points_y = cast_terrain_scan(
        mesh, pose_facing_y, width=320, height=64,
        noise_sigma=0.0, outlier_fraction=0.0, seed=0,
    )
    # Same world geometry, rotated sensor: the set of ranges (distances)
    # observed must match even though individual XYZ directions differ.
    ranges_x = np.sort(np.linalg.norm(points_x, axis=1))
    ranges_y = np.sort(np.linalg.norm(points_y, axis=1))
    assert np.allclose(ranges_x, ranges_y, atol=1e-6)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sensor_noise.py tests/test_terrain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named
'rangeimage.sensor_noise'` and `ImportError: cannot import name
'cast_terrain_scan'`.

- [ ] **Step 3: Implement**

`rangeimage/sensor_noise.py`: move `generate_synthetic_scene`'s
noise/clip/outlier/max_range block (currently its last ~15 lines)
into `apply_sensor_noise`, parameterized exactly as the Interfaces
block states, keeping the exact same RNG call sequence and constants
(`_SHORT_OUTLIER_RANGE`, `_LONG_OUTLIER_RANGE`, `_MIN_RANGE` move here
too). Refactor `generate_synthetic_scene` in `rangeimage/synthetic.py`
to call `apply_sensor_noise(clean_distances, directions, rng,
noise_sigma, outlier_fraction, max_range)` and return its result
directly, deleting the now-duplicated inline logic - this must not
change `generate_synthetic_scene`'s observable behavior at all (same
seed must give the exact same output, since the RNG call order is
unchanged), which is what Task 3's completion contract checks below.

`cast_terrain_scan` in `rangeimage/terrain.py`: build the oversampled
azimuth/elevation grid at `width * h_oversample` by `height *
v_oversample` (not `generate_synthetic_scene`'s single-scalar
pattern), apply the same per-sample angular jitter `generate_synthetic_scene`
uses, convert to unit direction vectors in the *sensor's local* frame,
then rotate every direction by the pose's yaw (`pose[3]`, degrees) to
get *world*-frame directions; ray-cast from the pose's world position
`(pose[0], pose[1], pose[2])` against `mesh` to get clean world-frame
hit distances (reuse `mesh.ray.intersects_location`, distance = norm of
`hit - pose_position`; rays with no hit get `np.inf`, matching
`_cast_rays`'s convention in `synthetic.py`); call `apply_sensor_noise`
with the *sensor-local* directions (not the world-frame ones) and the
clean distances, so its returned XYZ points are already
sensor-relative, matching every other function's convention.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sensor_noise.py tests/test_terrain.py -v`
Expected: PASS

- [ ] **Step 5: Run the existing synthetic-scene tests to confirm the
      refactor changed nothing observable**

Run: `pytest tests/test_synthetic.py -v`
Expected: PASS, unchanged (these tests were not modified by this task;
a pass here is the proof the refactor is behavior-preserving)

- [ ] **Step 6: Run the full suite**

Run: `pytest -q`
Expected: PASS, all tests green (or the terrain-specific ones SKIPPED,
per the external-repo guard)

- [ ] **Step 7: Commit**

```bash
git add rangeimage/sensor_noise.py rangeimage/synthetic.py rangeimage/terrain.py tests/test_sensor_noise.py tests/test_terrain.py
git commit -m "Extract apply_sensor_noise; add cast_terrain_scan (real Mid-360 spec, Embree ray-casting)"
```

---

### Task 4: `TerrainRangeImageDataset`

**Files:**
- Create: `rangeimage/terrain_dataset.py`
- Test: `tests/test_terrain_dataset.py`

**Interfaces:**
- Consumes: `load_terrain_mesh`, `generate_rover_path`,
  `cast_terrain_scan`, `LIVOX_MID360_H_FOV`, `LIVOX_MID360_V_FOV`
  (Tasks 1-3); `build_multichannel_image` (existing,
  `rangeimage.channels`).
- Produces: `TerrainRangeImageDataset(worlds: tuple[str, ...], width:
  int = 320, height: int = 64, base_seed: int = 0,
  gazebo_simulation_root: Path = DEFAULT_GAZEBO_SIMULATION_ROOT)` -
  `torch.utils.data.Dataset`; `__len__() -> int` (sum of each
  requested world's path length); `__getitem__(i) -> torch.Tensor`,
  shape `(5, height, width)`, dtype `float32`, no NaNs.

- [ ] **Step 1: Write the failing tests**

```python
import torch

from rangeimage.terrain_dataset import TerrainRangeImageDataset

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


@requires_gazebo_simulation
def test_terrain_dataset_len_matches_total_path_length():
    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert len(dataset) > 0


@requires_gazebo_simulation
def test_terrain_dataset_item_shape_dtype_no_nan():
    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    sample = dataset[0]
    assert sample.shape == (5, 16, 80)
    assert sample.dtype == torch.float32
    assert not torch.isnan(sample).any()


@requires_gazebo_simulation
def test_terrain_dataset_composes_multiple_worlds():
    one_world = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    two_worlds = TerrainRangeImageDataset(worlds=("erc2026", "arch2025"), width=80, height=16)
    assert len(two_worlds) > len(one_world)


@requires_gazebo_simulation
def test_terrain_dataset_same_index_is_deterministic():
    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert torch.equal(dataset[0], dataset[0])
```

(Import `DEFAULT_GAZEBO_SIMULATION_ROOT` and `pytest` at the top of
this file alongside the above, matching `tests/test_terrain.py`'s
pattern.)

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_terrain_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named
'rangeimage.terrain_dataset'`

- [ ] **Step 3: Implement `rangeimage/terrain_dataset.py`**

In `__init__`, for each requested world: `load_terrain_mesh`, then
`generate_rover_path`, caching both per world. Build a flat index: a
list of `(world, pose)` pairs, one per waypoint across every requested
world's path (concatenated in the order `worlds` was given).
`__len__`: length of that flat index. `__getitem__(i)`: look up its
`(world, pose)`, call `cast_terrain_scan(mesh_for_world, pose, width,
height, h_fov=LIVOX_MID360_H_FOV, v_fov=LIVOX_MID360_V_FOV,
seed=base_seed + i)`, then `build_multichannel_image(points, width,
height, LIVOX_MID360_H_FOV, LIVOX_MID360_V_FOV, channels=("range",
"occupancy", "normals"))`, NaN-replaced and permuted to `(5, H, W)`
`float32` - same pattern as `RangeImageDataset.__getitem__`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_terrain_dataset.py -v`
Expected: PASS (4 tests, or SKIPPED if the external repo is absent)

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: PASS (terrain tests SKIPPED if the external repo is absent,
otherwise PASS; nothing FAILs either way)

- [ ] **Step 6: Commit**

```bash
git add rangeimage/terrain_dataset.py tests/test_terrain_dataset.py
git commit -m "Add TerrainRangeImageDataset: drop-in real-terrain alternative to RangeImageDataset"
```

---

### Task 5: Visual QA script

**Files:**
- Create: `generate_terrain_data.py`
- Test: `tests/test_generate_terrain_data.py`
- Modify: `pyproject.toml` (add `trimesh`, `embreex`, `rtree` dependencies)

**Interfaces:**
- Consumes: `TERRAIN_WORLDS`, `load_terrain_mesh`, `generate_rover_path`,
  `cast_terrain_scan` (Tasks 1-3); `build_multichannel_image`
  (existing); matplotlib figure-saving conventions from `demo.py`.
- Produces: `main(worlds: tuple[str, ...], output_dir: str = "terrain_output",
  samples_per_world: int = 3, width: int = 320, height: int = 64, seed:
  int = 0) -> list[str]` (saved figure paths); a `__main__` CLI wrapping
  it, matching `demo.py`'s `argparse` convention.

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

from generate_terrain_data import main
from rangeimage.terrain import DEFAULT_GAZEBO_SIMULATION_ROOT

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


@requires_gazebo_simulation
def test_main_writes_figures_for_each_requested_world(tmp_path):
    paths = main(
        worlds=("erc2026",),
        output_dir=str(tmp_path),
        samples_per_world=2,
        width=80,
        height=16,
        seed=0,
    )
    assert len(paths) > 0
    for p in paths:
        path = Path(p)
        assert path.exists()
        assert path.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_generate_terrain_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named
'generate_terrain_data'`

- [ ] **Step 3: Add dependencies, then implement**

Add `"trimesh>=4.0"`, `"embreex>=2.17"`, `"rtree>=1.0"` to
`pyproject.toml`'s `dependencies`; `pip install -e .`.

`generate_terrain_data.py`: for each requested world, load its mesh and
path (Tasks 1-2), pick `samples_per_world` waypoints spread evenly
across the path, and for each: `cast_terrain_scan` + a point-cloud
scatter figure (reuse `demo.py`'s `_save_point_cloud_figure`-style
plot, imported or duplicated minimally) and a range-image heatmap
(reuse the single-panel style from `demo.py`'s range image figure, not
its with/without-rejection comparison, since this is a single pass).
Name files so world and waypoint are identifiable
(`<world>_<index>_point_cloud.png`, `<world>_<index>_range_image.png`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_generate_terrain_data.py -v`
Expected: PASS (or SKIPPED if the external repo is absent)

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: PASS (terrain tests SKIPPED if the external repo is absent)

- [ ] **Step 6: Commit**

```bash
git add generate_terrain_data.py tests/test_generate_terrain_data.py pyproject.toml
git commit -m "Add generate_terrain_data.py: visual QA for the terrain pipeline"
```
