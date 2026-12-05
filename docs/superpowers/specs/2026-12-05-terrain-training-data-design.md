# Terrain-Based Training Data (Simulated Rover Drive)

## Intent and why

Generate realistic training data by simulating the actual Livox Mid-360
on the actual rover, driving across the actual terrain meshes used in
`~/git/core/gazebo_simulation` - not another synthetic room. This
replaces the current all-synthetic data source with real-world-derived
geometry while staying inside the exact same downstream pipeline
(`build_multichannel_image`, `RangeImageAutoencoder`, `train.py`), so
nothing built so far needs to change to consume it.

## What I found (grounds every decision below)

- Five real terrain worlds exist, each a mesh:
  `erc2026`/`arc2026`/`arch2025` are large open Mars-yard-style fields
  (37-83m across, ~2.5-7m height variation); `lava_tube`/`airlock` are
  small enclosed structures. Files: `.stl` (the three fields, via
  `trimesh`-loadable collision meshes) or `.obj` (the two enclosed
  ones) - all load fine.
- The real sensor is already specified, in
  `scorpio_sim_description/urdf/sensors.xacro`: a `gpu_lidar` named
  `mid360` - **360deg horizontal x -7deg..+52deg vertical, 1280x64 ray
  grid, 0.1-40m range, Gaussian noise sigma=0.02**. The real Livox
  driver then keeps "a random ~20k" of these rays per frame to emulate
  the hardware's actual (sparser) point density.
- The sensor's height above ground is derivable from the rover's own
  URDF (`~/git/core/description/urdf/scorpio9.urdf.xacro`), by summing
  three fixed-joint z-offsets along `base_footprint -> base_link ->
  mast_link -> lidar_link`: `0.383 + 0.692022 + (-0.037338) =
  1.037684m`. `xacro`/ROS2 aren't installed here, so this is a
  hand-traced constant (cited by joint name and file, not a live
  expansion) rather than something computed by running their tooling.
- Gazebo/ROS2 aren't installed in this environment, so actually running
  their simulation to capture sensor output isn't realistic here, and
  isn't necessary: the terrain is just a static mesh, and the sensor's
  full spec is already public in the files above. Loading the mesh and
  ray-casting it in Python, using those exact parameters, is a close,
  honest emulation of what their sensor produces over that terrain -
  not byte-identical to Gazebo's own raycaster, but built from the same
  numbers.
- **Performance matters more than expected.** Spiked `trimesh`'s default
  (rtree-based) ray-mesh intersection first: 327,680 rays took 56.6s on
  `erc2026`'s mesh - far too slow for "tons of data." Spiked the
  Embree-backed backend (`trimesh.ray.ray_pyembree`, via the `embreex`
  package) next: 1,310,720 rays (the *full* 1280x64 grid at
  oversample=4) in 0.25s. Embree is the only viable backbone for this
  at any real volume; `embreex` installed cleanly here.
- Two terrains have real course data, not just raw geometry:
  `arc2026/fence_area.csv` is a surveyed closed polygon (the course
  boundary's centerline) - a natural driving loop. `erc2026/points.csv`
  is a set of named survey waypoints (science targets, by the look of
  the `S`/`L`/`W`/`P` prefixes) with no defined visiting order, so it
  doesn't define a path on its own.

## Goals

- `rangeimage/terrain.py`: load a named terrain's mesh; find ground
  height at an (x, y) via a downward ray; generate a driving path
  across a terrain (a real surveyed loop where one exists, a straight
  line across the footprint's long axis otherwise); cast a Mid-360-spec
  scan from a given pose (position + heading) against the mesh,
  returning sensor-relative XYZ points in the same shape
  `generate_synthetic_scene` already produces, so the existing
  noise/outlier injection and `build_multichannel_image` need no
  changes.
- `rangeimage/terrain_dataset.py`: `TerrainRangeImageDataset`, the
  terrain analogue of `RangeImageDataset` - indexes into (terrain,
  waypoint, noise-seed) and returns the same `(5, H, W)` tensor shape,
  so it's a drop-in alternative (or addition) to `RangeImageDataset` in
  `train.py`.
- A small visual QA script (same role as `demo.py`): render a handful of
  waypoints per terrain (point cloud, range image, normals) so the data
  can be *looked at* before trusting it for training, not just trusted
  by shape-checking.
- Output resolution chosen so the real sensor's own 1280x64 raycast
  grid falls out exactly: `width=320, height=64, h_oversample=4,
  v_oversample=1` (independent horizontal/vertical factors - see
  Decided; a single shared scalar can't produce this shape).

## Non-goals (this pass)

- Not running the actual Gazebo/ROS2 simulation stack - infeasible
  here, and unnecessary given the sensor's full spec is already public.
- No rover body tilt/suspension simulation - the sensor's roll/pitch
  stay level; only position and yaw (heading along the path) vary.
  Real terrain slope would tilt the rover body somewhat; out of scope
  for this pass; flagged as a known simplification, not hidden.
- No path planning / obstacle avoidance for the 3 terrains without
  real course data - a straight line across the footprint may clip
  through a rock or wall on an unlucky terrain; waypoints where the
  downward ray fails are simply dropped, not rerouted around.
- No bulk export of pre-rendered files - `TerrainRangeImageDataset`
  generates on demand from a seed, exactly like `RangeImageDataset`,
  rather than materializing "tons" of individual saved tensors to disk.

## Anti-goals

- Hardcoding `~/git/core/gazebo_simulation`'s absolute path into the
  library - it's an external, user-specific repo this project doesn't
  own; the root is a parameter/env var with that path only as a
  default.
- Silently falling back to the straight-line path for `arc2026` because
  it's easier than reading the real fence-area CSV that's sitting right
  there - the real course data is used where it exists.
- A ray-casting approach that "works" at demo scale but turns out to
  take hours at the volume actually asked for ("tons of data") - this
  is why the Embree backend was spiked and benchmarked before being
  written into this design, not assumed.

## Constraints

- New dependencies: `trimesh`, `embreex` (fast ray-mesh intersection -
  the plain rtree-based path is 200x+ slower and not viable at volume),
  `rtree` (trimesh's own dependency for other spatial queries).
- Terrain mesh files are read from `<gazebo_simulation_root>/scorpio_sim_worlds/models/<world>/meshes/...`,
  with `gazebo_simulation_root` defaulting to `~/git/core/gazebo_simulation`
  but overridable (parameter / environment variable).
- Sensor spec matches `sensors.xacro` exactly: `h_fov=(-180, 180)`,
  `v_fov=(-7.0, 52.0)`, `max_range=40.0`, default `noise_sigma=0.02`.
- Sensor height above ground: `1.037684` (derived above, cited by
  source joints/file in code, not just a bare number).

## Approaches considered

**Ray-mesh intersection backend** - trimesh's default (rtree/pure
Python) vs. Embree (`embreex`). Embree chosen: benchmarked ~220x faster
on the actual terrain mesh at the actual ray counts this needs (0.25s
vs. 56.6s for a comparable ray count) - not a marginal optimization,
the difference between "generates tons of data" and "doesn't."

**Driving path source** - a single generic strategy (straight line
across the footprint) for every terrain vs. using real course data
where it exists. Real-data-first chosen for `arc2026` (its
`fence_area.csv` is an actual surveyed loop, strictly better than a
synthetic line); straight-line-across-the-long-axis kept as the
fallback for the other four, where no equivalent path data exists (or,
for `erc2026`, exists only as unordered waypoints).

**Terrain representation** - a 2D heightmap (fast ray-marching, no mesh
library needed) vs. the real triangle mesh. Real mesh chosen:
`lava_tube` is a literal tube/cave with overhangs, which a
single-valued heightmap `z = f(x, y)` cannot represent at all; using
the real mesh for every terrain keeps one code path instead of
special-casing the enclosed ones.

## Decided (how it gets built)

- **`rangeimage/terrain.py`:**
  - `DEFAULT_GAZEBO_SIMULATION_ROOT = Path("~/git/core/gazebo_simulation").expanduser()`
  - `TERRAIN_WORLDS`: name -> relative mesh path, e.g. `{"erc2026":
    "scorpio_sim_worlds/models/erc2026/meshes/erc2026_collision.stl",
    "lava_tube": "scorpio_sim_worlds/models/lava_tube/meshes/lava_tube.obj",
    ...}` (all 5).
  - `LIVOX_MID360_H_FOV = (-180.0, 180.0)`, `LIVOX_MID360_V_FOV = (-7.0,
    52.0)`, `LIVOX_MID360_MAX_RANGE = 40.0`, `ROVER_LIDAR_HEIGHT =
    1.037684` (comment cites the exact joints/file).
  - `load_terrain_mesh(world, gazebo_simulation_root=...) ->
    trimesh.Trimesh`, using the Embree-backed ray intersector
    (`trimesh.ray.ray_pyembree.RayMeshIntersector`) as the mesh's `.ray`.
  - `ground_height(mesh, x, y, search_height=200.0) -> float | None`:
    cast straight down from `(x, y, search_height)`, collect *every*
    intersection along the ray (not just the first), and return the
    **lowest** hit whose face normal points upward (z-component above
    a threshold, e.g. 0.5) - `None` if there is no such hit. A single
    "first hit" ray is wrong for the two enclosed terrains: verified
    by ray-casting both `lava_tube` and `airlock`'s real meshes during
    the builder check - a downward ray there crosses 2-4 surfaces (the
    outer rock/roof *and* the interior floor), and the first hit is the
    roof, not anything walkable. The upward-normal-and-lowest rule
    finds the actual floor for the three open fields too (where
    there's normally only one such hit anyway), so it's one rule, not
    a special case for the caves.
    Known limitation, not hidden: this is a best-effort heuristic, not
    guaranteed correct for complex interior geometry (a ledge or
    overhang with its own upward-facing patch could still be picked
    over the true floor) - if `lava_tube`/`airlock`'s generated path
    turns out sparse or visibly wrong once built, treating those two
    as lower-priority for this pass (vs. investing in a real interior
    path source) is an acceptable outcome, not a regression to fix
    blindly.
  - `generate_rover_path(world, mesh, step=2.0) -> list[(x, y, z,
    yaw_deg)]`: for `arc2026`, resample `fence_area.csv`'s polygon at
    `step`-meter arc-length intervals (closed loop, yaw = direction of
    travel along it); for every other world, a straight line across the
    longer of the mesh's XY bounding-box axes, sampled every `step`
    meters, yaw = that axis's direction. Every waypoint's z is
    `ground_height(...) + ROVER_LIDAR_HEIGHT`; waypoints where
    `ground_height` returns `None` are dropped.
  - `cast_terrain_scan(mesh, pose, width, height, h_fov=LIVOX_MID360_H_FOV,
    v_fov=LIVOX_MID360_V_FOV, h_oversample=4, v_oversample=1,
    noise_sigma=0.02, outlier_fraction=0.03, jitter_frac=0.5,
    max_range=LIVOX_MID360_MAX_RANGE, seed=None) -> np.ndarray`: builds
    its own oversampled azimuth/elevation grid - `width * h_oversample`
    by `height * v_oversample`, **not** `generate_synthetic_scene`'s
    single shared `oversample` scalar, which can't produce 1280x64 (it
    would give 1280x256 at `oversample=4` - caught and verified during
    the builder check). `v_oversample` defaults to `1`, not 4: a real
    Livox has a fixed 64 physical beam lines, a hardware count that
    cannot be "oversampled" the way azimuth angle (continuous, and
    genuinely denser than the output grid) can - so `width=320,
    height=64, h_oversample=4, v_oversample=1` reproduces the real
    1280x64 raycast grid exactly, with each output row corresponding to
    one real beam line rather than an aggregate of several. Converts
    the grid to *world*-frame ray directions using the pose's yaw,
    ray-casts from the pose's world position against `mesh`, converts
    hit points back to *sensor*-relative XYZ (subtract position,
    un-rotate by yaw) - matching every other function's "points
    relative to the sensor" convention - then applies the exact same
    noise/jitter/outlier/max_range logic `generate_synthetic_scene`
    already has (factored into a small shared helper both call, rather
    than duplicated).
- **`rangeimage/terrain_dataset.py`:** `TerrainRangeImageDataset(worlds:
  tuple[str, ...], width=320, height=64, base_seed=0,
  gazebo_simulation_root=...)` - builds each requested world's mesh and
  path once at construction; `__len__` is the total waypoint count
  across all requested worlds; `__getitem__(i)` resolves `i` to a
  (world, waypoint) pair, calls `cast_terrain_scan(..., seed=base_seed +
  i)`, then `build_multichannel_image(..., channels=("range",
  "occupancy", "normals"))`, NaN-replaced and permuted to `(5, H, W)`
  exactly like `RangeImageDataset`.
- **QA script** (name/exact figures left to the builder, same spirit as
  `demo.py`): for each requested world, render a few waypoints along its
  path (point cloud, range image, normals) to PNGs, so generated
  terrain data can be visually sanity-checked before training on it.

## What's left to the builder

- Exact QA script name/CLI shape and which/how-many waypoints per
  terrain it renders by default.
- Exact waypoint `step` default (pick something that gives a reasonable
  number of waypoints per terrain without excessive overlap between
  consecutive scans).
- Whether `TerrainRangeImageDataset` and `RangeImageDataset` should
  share a common base class now or stay independent until a second real
  use for sharing one emerges (YAGNI leans toward independent for now).
- Exact shared-helper boundary between `synthetic.py` and `terrain.py`
  for the noise/outlier/max_range logic - whichever split keeps both
  call sites simplest, since both already need the identical formula.
