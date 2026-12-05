# Terrain Data Quality Fixes

## Intent and why

Dumping actual training-resolution samples (`output/terrain_inspect/`)
showed two problems with the terrain training data, both confirmed by
direct ray-casting, not just inspection:

1. **Enclosed-world paths are wrong.** `generate_rover_path`'s straight-
   line-across-bounding-box fallback, used for every world except
   `arc2026`, drives `lava_tube` and `airlock` across the *outside* of
   the structure, not through it. Confirmed: at a straight-line
   waypoint `(-1.64, -4.05)` in `lava_tube`, `ground_height` correctly
   returns `1.22` (the rock's outer surface) while the regression
   test's interior point nearby sits at `-0.62` - over a meter and a
   half lower, inside the tube. Result: `lava_tube`'s 7 samples average
   1.2% occupancy (effectively blank); `airlock`'s swing from 0% to 99%
   as the line clips the doorway for one or two of its 7 waypoints.
2. **Open worlds are honestly but wastefully sparse.** The Mid-360's
   real vertical FOV (`-7°` to `+52°`) mostly points at sky from a ~1m
   sensor height. Confirmed by measuring actual hit elevations across
   `erc2026`/`arc2026`/`arch2025`: the highest elevation that ever gets
   a return is `12.9°` (`arch2025`); the 99th percentile is under `10°`
   in all three. The top ~75% of every training image's rows (`15°` to
   `52°`) are permanently empty, regardless of path.

## Goals

- Enclosed worlds' driving paths stay inside the structure.
- Training images crop out the permanently-empty upper FOV, giving the
  model denser per-pixel supervision at the same pixel count.

## Non-goals

- General cave/interior path planning (true connectivity, dead-end
  avoidance, physically accurate driving). This is still an
  approximation, like the rest of the terrain pipeline - good enough to
  produce real interior scans, not a navigation stack.
- Changing `LIVOX_MID360_V_FOV` or `cast_terrain_scan`'s default FOV.
  The full sensor spec stays the single source of truth; cropping is a
  training-time choice layered on top, not a sensor-spec change.

## Constraints

- No new dependencies.
- `cast_terrain_scan`'s default behavior (full sensor FOV) is
  unchanged - existing callers/tests keep passing.

## Approaches considered

**Enclosed-world path:**
- *(picked)* Grid-sample candidate points across the bbox, keep only
  ones with a walkable floor *and* a ceiling within a bounded height
  above it (interior test, see Decided), order the survivors into a
  path by greedy nearest-neighbor chaining. Reuses `ground_height` and
  one extra upward ray-cast per candidate; no new dependency, and the
  interior/exterior test is independently verifiable (done above - real
  interior points at both `lava_tube` and `airlock` have a ceiling
  under 2m; every real exterior/open-field point tested has none).
- *Rejected: hand-authored waypoints per enclosed world.* Defeats the
  point of "simulate the real path from mesh geometry" and doesn't
  generalize if the meshes change.
- *Rejected: mesh skeletonization / medial-axis path.* Needs a new
  dependency (e.g. `scikit-image` for 3D skeletonization) for two
  worlds; grid-sample-and-chain is simpler and already verified to work
  on both.

**FOV cropping:**
- *(picked)* A new parameter on the training-data path only (not
  `cast_terrain_scan`'s default), restricting the vertical FOV used
  when building a dataset sample to the empirically-verified
  informative band.
- *Rejected: change `LIVOX_MID360_V_FOV` itself.* Would make the
  "default" sensor spec dishonest relative to the real hardware's
  published FOV, and would also crop `generate_terrain_data.py`'s QA
  visualizations, which should show the real, full scan.

## Decided

- **Interior test:** cast one extra ray straight up from
  `(x, y, ground_height(...) + 0.1)`; if it hits within
  `max_ceiling_height = 5.0` (empirically: real interior ceilings
  measured at `1.57m`/`1.84m`; every tested open-field/exterior point
  has no hit at all, i.e. `None`, well clear either way), the point
  counts as interior.
- **Which worlds use grid-sampled interior paths vs. the straight
  line:** try the interior-point grid sample first (same `step`
  spacing as the straight line, in both x and y); if it finds *any*
  interior points, use them (ordered by nearest-neighbor chaining) -
  this naturally covers `lava_tube`/`airlock`. If it finds none (every
  candidate is either non-walkable or has no ceiling), fall back to
  today's straight line - this naturally covers the three open worlds,
  which have no enclosed interior at all, without hardcoding which
  worlds are "which kind."
- **Path ordering:** classic greedy nearest-neighbor chain starting
  from the interior point closest to the world's origin - small point
  counts (grid-sampling a enclosed structure's modest footprint),
  O(n²) is fine.
- **FOV crop for training:** a new `TerrainRangeImageDataset` parameter
  `v_fov: tuple[float, float] = (-7.0, 15.0)` (default changed from the
  sensor's full `LIVOX_MID360_V_FOV`), passed through to
  `cast_terrain_scan`'s `v_fov` argument - `cast_terrain_scan` itself
  keeps `LIVOX_MID360_V_FOV` as its own default, so direct callers (the
  QA script, tests) are unaffected; only the dataset narrows it.
  `15°` gives margin over the measured `12.9°` max without being chosen
  to fit after the fact past that margin.

## What's left to the builder

- Exact grid-sampling resolution for the interior-point search (e.g.
  `step` in both axes vs. a finer sub-step) - pick a value that finds a
  non-trivial number of interior points for both `lava_tube` and
  `airlock` without being slow; verify by running it on both, not
  assuming.
- Exact function name/signature for the interior-point helper and the
  nearest-neighbor chaining helper.
- Whether `generate_rover_path` dispatches on "interior points found
  non-empty" internally, or whether that's exposed/testable as a
  separate function - builder's call, as long as the dispatch rule in
  Decided holds.
