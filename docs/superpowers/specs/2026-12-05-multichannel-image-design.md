# Multichannel Image Framework (range + occupancy, extensible)

## Intent and why

The range-image pipeline currently produces one (H, W) array. The next
consumer of this project (likely a model, given the "tensor" framing)
wants a stack of channels per pixel: range first, an occupancy mask
second, surface normals later. This design is the framework that makes
adding that third channel (and whatever comes after it) a small,
localized change instead of a rewrite.

## Goals

- `build_multichannel_image(points, width, height, ...) -> (H, W, C)`
  ndarray, stacking named channels in a caller-specified, documented
  order.
- Channel 1 (`"range"`): the existing range image, unchanged.
- Channel 2 (`"occupancy"`): 1.0 where a pixel got a reported value,
  0.0 where it's NaN - derived for free from the range image, no new
  per-point computation.
- Adding a future channel (surface normals, first candidate) means
  writing one new function with the same signature and adding it to a
  registry - not touching `project_to_range_image`, `build_multichannel_image`,
  or any existing channel.

## Non-goals (this pass)

- No per-point attribute carrying (the "ground-truth normal from the
  ray-caster" approach, option A from the conversation) - deferred; this
  pass only builds the image-space framework (option B).
- No actual normal-estimation implementation yet - that's the next
  channel, built on top of this once it exists.
- No torch or other tensor-library output - plain numpy `ndarray`
  (the torch dependency found in the repo was unintentional and is
  being ignored, per your last message).

## Anti-goals

- A fixed, hardcoded 2-tuple of channels that has to be unpacked by
  position everywhere - the channel set must stay a named, orderable
  list.
- Silent reordering: the output's channel order must always match the
  order the caller asked for, and that order must be easy to recover
  (not just tribal knowledge of "channel 0 is range").

## Constraints

- Numpy only, consistent with the project's existing dependency
  constraint.
- A single dtype across the stacked tensor (float), since occupancy
  needs to sit in the same array as range - represented as 0.0/1.0
  rather than a separate bool array.

## Approaches considered

**A - per-point attribute, carried through.** Points stop being bare
XYZ; the ray-caster is extended to emit the true analytic normal at
each hit; the projection core is generalized so any per-point
attribute rides the same grouping/outlier-survivor machinery as range.
Most extensible and most efficient (one sort serves every channel), but
commits now to a new per-point data model, and only gives ground-truth
normals for the synthetic scene - a real point cloud wouldn't have them.

**B - image-space, from the finished range image (chosen).** Channels
are plain functions of the already-built range image (and its
post-rejection point counts): occupancy now, and later a normals
channel estimated from depth gradients between neighboring pixels, the
standard technique in real range-image LiDAR pipelines. No change to
`project_to_range_image`; works identically for real or synthetic
range images. Chosen because it doesn't commit to a per-point data
model before normals' actual source is settled, and it's the smaller
change for what's wanted right now (occupancy + a slot for normals
later).

## Decided (how it gets built)

- New module `rangeimage/channels.py`.
- A channel is a plain function `(range_image, counts) -> (H, W)
  ndarray`, operating on the output of
  `project_to_range_image(..., return_counts=True)` - no re-projection,
  no per-point access.
- `occupancy_channel(range_image, counts) -> ndarray`:
  `(~np.isnan(range_image)).astype(float)`. `counts` is accepted for a
  uniform channel signature even though occupancy doesn't need it
  (every other image-space channel, including the future normals one,
  will want neighboring-pixel range values, which `range_image` alone
  already provides).
- A small registry (`CHANNELS: dict[str, Callable]`) mapping channel
  name -> function, with `"range"` handled as the identity (it *is*
  the thing other channels are computed from) and `"occupancy"`
  pointing at `occupancy_channel`.
- `build_multichannel_image(points, width, height, h_fov=DEFAULT_H_FOV,
  v_fov=DEFAULT_V_FOV, k=3.5, channels=("range", "occupancy")) -> ndarray`:
  projects once, looks up each requested channel by name, stacks the
  results with `np.stack(..., axis=-1)` in the order given.

## What's left to the builder

- Exact registry shape (plain dict vs. a tiny `register_channel`
  decorator) - whichever reads more naturally once "normals" is the
  second real entry.
- Whether `build_multichannel_image` also returns the channel-name
  tuple alongside the array (so a caller doesn't have to remember the
  order it asked for) - lean toward yes, it's nearly free.
- Test coverage: at minimum, a known-points case where occupancy
  correctly marks empty vs. filled pixels, and a check that channel
  order in the output matches the requested `channels` argument.
