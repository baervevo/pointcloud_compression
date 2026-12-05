# CNN Training Loop for the Range-Image Autoencoder

## Intent and why

Build a CNN autoencoder and a training loop around the existing
multichannel range-image pipeline, with first-class priority on
*watching the weights behave* during training - not shipping a
production compressor. This is explicitly a hands-on exercise in CNN
training dynamics: the loop should make it easy to see loss, weight
distributions, and gradient distributions evolve, side by side with
the model's actual reconstructions.

## Goals

- Fix `model/rangeimage_autoencoder.py` so `RangeImageAutoencoder` is a
  working `nn.Module` (see Decided - it currently crashes on
  construction and has no working `forward`).
- `RangeImageDataset`: repeatedly sample the existing fixed synthetic
  room (`generate_synthetic_scene` + `build_multichannel_image`,
  channels `("range", "occupancy", "normals")` - 5 channels), one
  distinct seed per sample index, as `(5, H, W)` float32 tensors with
  NaN range/normal values replaced by 0.
- A masked reconstruction loss: MSE computed only over occupied pixels
  (the occupancy channel, already part of the tensor, doubles as the
  mask) - the network is never trained to predict a value for
  genuinely empty space.
- `train.py`: a CLI training loop (same convention as `demo.py`/
  `benchmark.py`) that, every step/epoch, logs to TensorBoard:
  - the training loss curve (scalar)
  - a histogram of every trainable parameter (weight *and* bias) per
    layer - the explicit "see how the weights behave" ask
  - a histogram of every parameter's gradient per layer
  - periodically, a training sample's range channel next to the
    model's reconstructed range channel, so progress is visible by eye
  and saves a final model checkpoint.

## Non-goals (this pass)

- No production-quality compression: no latent quantization, no
  entropy coding, no benchmark against classical codecs.
- No randomized room geometry - one fixed room, varying only the
  noise/outlier/jitter realization per sample (per your confirmation).
- No learning-rate scheduling, batchnorm, dropout, or data augmentation
  unless training turns out to need them for a stable curve.
- No hyperparameter search - one reasonable configuration, easy to
  tweak later.

## Anti-goals

- Fixing the given model file's bugs silently, without naming them -
  they're named explicitly below and in the implementation plan.
- A masked loss whose mask could be silently inverted or ignored and
  still "look like it's training" - this needs a test that would catch
  that specifically, not just an end-to-end smoke test.
- Treating the weight/gradient visualization as an afterthought bolted
  onto a finished loop - it's logged every step as a first-class part
  of the loop, not a separate pass over a checkpoint.

## Constraints

- PyTorch (already present) plus the `tensorboard` package (present in
  `torch.utils.tensorboard`'s import chain but not yet installed -
  added as a real dependency now that there's a use for it).
- CPU is fine; device resolved automatically (`cuda` if available, else
  `cpu`) rather than assumed either way.

## Approaches considered

**Loss masking** - masked MSE (occupied pixels only) vs. full MSE over
the NaN-filled (0) tensor. Masked chosen: full MSE would reward the
network for predicting 0 across large genuinely-empty regions (several
of which exist by design - the `max_range` dropout corners), which is
learnable but teaches it to shrink toward a sentinel rather than learn
real structure.

**Latent shape** - a spatial feature-map bottleneck (what the given
model file already does) vs. a flattened single latent vector. Spatial
kept: matches the given file, scales to different input resolutions
without a reshape, and is the standard approach for image autoencoders.

**Dataset diversity** - fixed room, varying noise/outlier/jitter per
sample (chosen, per your confirmation) vs. randomized room layouts.
Fixed room chosen: the goal here is understanding training dynamics,
which doesn't need scene diversity; varied layouts are a natural,
separate follow-up.

## Decided (how it gets built)

- **`model/rangeimage_autoencoder.py` fixes:** (the file has moved since
  this doc was first drafted - this list reflects what's actually
  wrong in it as of the version reviewed, confirmed by hand-tracing
  each one, not what an earlier version had)
  - `super.__init__()` is missing its call parentheses (calling an
    unbound method descriptor on the `super` class itself, not on a
    `super()` proxy) - still crashes construction, now with
    `TypeError: descriptor '__init__' of 'super' object needs an
    argument` (confirmed), fixed by writing `super().__init__()`.
  - `latent_channels: int = 0` is still a degenerate default -
    becomes a required constructor argument.
  - The decoder's final upsample still targets a blind
    `scale_factor=2` rather than the exact input `(H, W)`, so
    resolutions not divisible by 4 silently mismatch (hand-traced:
    H=66 -> encoder gives 17 -> decoder gives 68 != 66) - fixed via
    `F.interpolate(recon, size=(H, W))` for the final upsample.
  - `in_channels` already defaults to `5` and `forward` is already a
    proper method - both fine as they stand, no change needed.
- **`rangeimage/dataset.py`:** `RangeImageDataset(torch.utils.data.Dataset)`,
  constructed with `width, height, num_samples, base_seed=0` plus the
  usual `h_fov`/`v_fov`/synthetic-scene knobs; `__getitem__(i)` calls
  `generate_synthetic_scene(..., seed=base_seed + i)`, then
  `build_multichannel_image(..., channels=("range","occupancy","normals"))`,
  replaces NaN with 0, and returns a `(5, H, W)` float32 tensor
  (channel-first, torch's convention - the library's own arrays stay
  channel-last `(H,W,C)`, converted at this one boundary).
- **`rangeimage/losses.py`:** `masked_mse_loss(recon, target, mask) ->
  scalar tensor`, where `mask` is the occupancy channel (shape
  `(B,1,H,W)` or broadcastable), computed as
  `((recon - target) ** 2 * mask).sum() / mask.sum().clamp(min=1)`.
- **`train.py`:** CLI (`--epochs`, `--batch-size`, `--num-samples`,
  `--width`, `--height`, `--latent-channels`, `--lr`, `--log-dir`,
  `--checkpoint-path`), builds the dataset + a `DataLoader`,
  instantiates `RangeImageAutoencoder`, trains with `Adam`, and inside
  the step loop:
  - computes `masked_mse_loss` on `(recon, batch, batch[:, 1:2])`
    (channel 1 is occupancy)
  - logs the scalar loss every step
  - logs `model.named_parameters()` weight and gradient histograms
    once per epoch (every step would be excessive log volume for
    little extra insight)
  - logs a sample range-channel vs. reconstructed-range-channel image
    pair once per epoch
  - saves `model.state_dict()` to `--checkpoint-path` after training
    completes.

## What's left to the builder

- Exact defaults for `latent_channels`, learning rate, epoch count,
  and dataset size - pick values that produce a visibly decreasing
  loss curve and legible weight/gradient histograms in a short runtime
  (seconds to low minutes on CPU).
- Whether training instability calls for batchnorm/LR scheduling -
  add only if the default configuration's loss curve is actually
  unstable, not preemptively.
- Exact TensorBoard tag naming - `model.named_parameters()`'s own
  names (e.g. `encoder.0.weight`) are simplest and clearest.
