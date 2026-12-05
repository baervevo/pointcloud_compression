# CNN Training Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the given `RangeImageAutoencoder`, add a dataset, a masked reconstruction loss, and a `train.py` CLI loop that logs per-layer weight and gradient histograms (plus sample reconstructions) to TensorBoard every epoch.

**Architecture:** `RangeImageDataset` repeatedly samples the existing fixed synthetic room (varying seed) into `(5, H, W)` float32 tensors (range, occupancy, normal x3), NaN replaced with 0. `RangeImageAutoencoder` is a small strided-conv encoder / upsample-conv decoder, fixed so it actually constructs and handles any `(H, W)` exactly. `masked_mse_loss` uses the occupancy channel (already part of the tensor) as the loss mask. `train.py` wires these into a standard PyTorch training loop with `torch.utils.tensorboard.SummaryWriter` logging.

**Tech Stack:** Python, PyTorch (already present), `tensorboard` (added as a dependency this plan).

**Spec:** `docs/superpowers/specs/2026-12-05-cnn-training-loop-design.md`

## Global Constraints

- PyTorch + `tensorboard` only as new dependencies (spec Constraints).
- `masked_mse_loss` divides by `mask.sum()` clamped to at least 1, so an
  all-empty sample gives a defined (not NaN/Inf) loss (spec Decided).
- Dataset channel order is `("range", "occupancy", "normals")` - index
  0 is range, index 1 is occupancy, indices 2-4 are the normal's x/y/z
  (spec Decided) - `batch[:, 1:2]` is the mask everywhere it's used.
- `RangeImageAutoencoder(in_channels=5, latent_channels=<required>)`;
  the decoder's final upsample targets the exact input `(H, W)`, not a
  blind `scale_factor=2` (spec Decided).

## Review Focus

- A resolution not divisible by 4 (e.g. `H=66, W=67`) silently
  producing a reconstruction shape that doesn't match the input - the
  specific bug the decoder fix targets; a reasonable user expects any
  `(H, W)` to round-trip to the same shape.
- A masked-loss implementation that silently ignores the mask (e.g.
  falls back to `.mean()` over everything) and still produces a
  plausible-looking decreasing loss curve - a reasonable user expects
  the loss to be provably insensitive to reconstruction error at
  unmasked (empty) positions, not just "looks about right."
- An all-empty sample (every pixel unoccupied - possible given the
  synthetic scene's `max_range` dropout corners) producing a NaN/Inf
  loss that would poison a batch average or `.backward()` - a
  reasonable user expects training to stay numerically stable even if
  one sample in a batch happens to be mostly/fully empty.
- Dataset non-determinism: the same index returning a different sample
  on a second access would make training non-reproducible and
  debugging much harder - a reasonable user expects `dataset[i]` to be
  stable.
- The training loop silently logging nothing useful (e.g. an
  `add_histogram` call that no-ops on a detached/empty tensor, or a
  typo'd tag that overwrites itself every step) - a reasonable user
  who asked specifically to "see how the weights behave" expects the
  TensorBoard log directory to actually contain real histogram data
  after a run, not just an empty or trivial event file.

---

### Task 1: Fix `RangeImageAutoencoder`

**Files:**
- Modify: `model/rangeimage_autoencoder.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces: `RangeImageAutoencoder(in_channels: int = 5, latent_channels: int)`
  (no default for `latent_channels`), `forward(x: torch.Tensor) ->
  tuple[torch.Tensor, torch.Tensor]` where `x` is `(B, in_channels, H,
  W)`, returning `(recon, latent)` with `recon.shape == x.shape`
  exactly for *any* `H, W`, and `latent.shape == (B, latent_channels,
  ceil(H/4)-ish, ceil(W/4)-ish)` (exact encoder-determined size, not
  pinned by later tasks).

- [ ] **Step 1: Write the failing tests**

```python
import torch

from model.rangeimage_autoencoder import RangeImageAutoencoder


def test_model_constructs_without_error():
    RangeImageAutoencoder(in_channels=5, latent_channels=8)


def test_forward_pass_shape_matches_input_for_standard_resolution():
    model = RangeImageAutoencoder(in_channels=5, latent_channels=8)
    x = torch.randn(2, 5, 64, 180)
    recon, latent = model(x)
    assert recon.shape == x.shape
    assert latent.shape == (2, 8, 16, 45)


def test_forward_pass_shape_matches_input_for_non_multiple_of_4_resolution():
    # 66 and 67 are not divisible by 4 - the decoder's two upsamples
    # must still land on exactly (66, 67), not whatever a blind second
    # scale_factor=2 would give (68, 68 in the old, broken version).
    model = RangeImageAutoencoder(in_channels=5, latent_channels=8)
    x = torch.randn(1, 5, 66, 67)
    recon, latent = model(x)
    assert recon.shape == (1, 5, 66, 67)


def test_forward_pass_is_differentiable():
    model = RangeImageAutoencoder(in_channels=5, latent_channels=8)
    x = torch.randn(1, 5, 32, 32)
    recon, _ = model(x)
    recon.sum().backward()
    first_conv = model.encoder[0]
    assert first_conv.weight.grad is not None
    assert torch.any(first_conv.weight.grad != 0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_model.py -v`
Expected: FAIL - `test_model_constructs_without_error` fails with
`TypeError: descriptor '__init__' of 'super' object needs an argument`
(the current file's actual bug); the rest error for the same reason
(construction never succeeds).

- [ ] **Step 3: Fix `model/rangeimage_autoencoder.py`**

Replace `super.__init__()` with `super().__init__()`. Change
`latent_channels: int = 0` to `latent_channels: int` (required, no
default). Restructure the decoder so its *second* (final) upsample
targets the exact input size instead of a second blind
`scale_factor=2`: split the current single `self.decoder` Sequential
into two conv+ReLU blocks (`self.decoder_block1`,
`self.decoder_block2`, same layers as today, just regrouped) plus the
final `nn.Conv2d(16, in_channels, ...)` as `self.decoder_out`; in
`forward`, read `height, width = x.shape[-2], x.shape[-1]` up front,
upsample the latent by `scale_factor=2` (via
`torch.nn.functional.interpolate`) before `decoder_block1`, then
upsample again via `F.interpolate(..., size=(height, width))` before
`decoder_block2`, then apply `decoder_out`. `in_channels` already
defaults to `5` and `forward` is already a proper method - leave both
as they are.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_model.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add model/rangeimage_autoencoder.py tests/test_model.py
git commit -m "Fix RangeImageAutoencoder: super().__init__(), required latent_channels, exact-size decoder upsample"
```

---

### Task 2: Masked reconstruction loss

**Files:**
- Create: `rangeimage/losses.py`
- Test: `tests/test_losses.py`

**Interfaces:**
- Produces: `masked_mse_loss(recon: torch.Tensor, target: torch.Tensor,
  mask: torch.Tensor) -> torch.Tensor` (0-dim scalar tensor). `mask` is
  broadcastable against `recon`/`target` (shape `(B, 1, H, W)` against
  `(B, C, H, W)`); values are assumed 0.0/1.0.

- [ ] **Step 1: Write the failing tests**

```python
import torch

from rangeimage.losses import masked_mse_loss


def test_masked_mse_loss_is_zero_when_masked_positions_match():
    target = torch.zeros(1, 2, 2, 2)
    recon = target.clone()
    recon[0, :, 1, 1] = 999.0  # mismatch at an unmasked position
    mask = torch.zeros(1, 1, 2, 2)
    mask[0, 0, 0, 0] = 1.0  # only this position is masked "in"
    loss = masked_mse_loss(recon, target, mask)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_masked_mse_loss_ignores_discrepancy_at_unmasked_positions():
    # The anti-goal check: wildly different values at unmasked
    # positions must not leak into the loss at all.
    target = torch.zeros(1, 1, 2, 2)
    recon = torch.zeros(1, 1, 2, 2)
    recon[0, 0, 1, 1] = 1_000_000.0
    mask = torch.zeros(1, 1, 2, 2)
    mask[0, 0, 0, 0] = 1.0
    loss = masked_mse_loss(recon, target, mask)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_masked_mse_loss_computes_known_value():
    target = torch.zeros(1, 1, 1, 2)
    recon = torch.tensor([[[[2.0, 5.0]]]])  # squared errors: 4, 25
    mask = torch.tensor([[[[1.0, 0.0]]]])  # only the first counts
    loss = masked_mse_loss(recon, target, mask)
    assert torch.isclose(loss, torch.tensor(4.0))


def test_masked_mse_loss_is_finite_for_all_zero_mask():
    target = torch.zeros(1, 1, 2, 2)
    recon = torch.ones(1, 1, 2, 2)
    mask = torch.zeros(1, 1, 2, 2)
    loss = masked_mse_loss(recon, target, mask)
    assert torch.isfinite(loss)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_losses.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rangeimage.losses'`

- [ ] **Step 3: Implement `rangeimage/losses.py`**

`masked_mse_loss(recon, target, mask)`: `squared_error = (recon -
target) ** 2 * mask`; return
`squared_error.sum() / mask.sum().clamp(min=1)`. `mask` broadcasts
across the channel dimension automatically (PyTorch broadcasting), so
a single-channel mask against a multi-channel `recon`/`target` applies
to every channel equally.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_losses.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add rangeimage/losses.py tests/test_losses.py
git commit -m "Add masked_mse_loss: reconstruction loss over occupied pixels only"
```

---

### Task 3: `RangeImageDataset`

**Files:**
- Create: `rangeimage/dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `generate_synthetic_scene(...)` from `rangeimage.synthetic`,
  `build_multichannel_image(points, width, height, ..., channels=(...))
  -> (H, W, C)` from `rangeimage.channels` (existing).
- Produces: `RangeImageDataset(width: int, height: int, num_samples:
  int, base_seed: int = 0, **synthetic_scene_kwargs)` -
  `torch.utils.data.Dataset` subclass; `__len__() -> int` (returns
  `num_samples`); `__getitem__(i: int) -> torch.Tensor`, shape `(5, H,
  W)`, dtype `float32`, no NaNs.

- [ ] **Step 1: Write the failing tests**

```python
import torch

from rangeimage.dataset import RangeImageDataset

WIDTH, HEIGHT, NUM_SAMPLES = 36, 16, 4


def test_dataset_len_matches_num_samples():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    assert len(dataset) == NUM_SAMPLES


def test_dataset_item_shape_and_dtype():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    sample = dataset[0]
    assert sample.shape == (5, HEIGHT, WIDTH)
    assert sample.dtype == torch.float32


def test_dataset_item_has_no_nan():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    sample = dataset[0]
    assert not torch.isnan(sample).any()


def test_dataset_occupancy_channel_is_binary():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    occupancy = dataset[0][1]
    assert set(torch.unique(occupancy).tolist()) <= {0.0, 1.0}


def test_dataset_same_index_is_deterministic():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    assert torch.equal(dataset[0], dataset[0])


def test_dataset_different_indices_differ():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    assert not torch.equal(dataset[0], dataset[1])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rangeimage.dataset'`

- [ ] **Step 3: Implement `rangeimage/dataset.py`**

`RangeImageDataset(torch.utils.data.Dataset)`: store `width, height,
num_samples, base_seed`, and any extra `generate_synthetic_scene`
keyword args (`oversample`, `noise_sigma`, `outlier_fraction`,
`max_range`, `h_fov`, `v_fov`, ...) as fields, defaulted the same as
`generate_synthetic_scene`'s own defaults. `__len__`: `num_samples`.
`__getitem__(i)`: `points = generate_synthetic_scene(width, height,
seed=base_seed + i, **extra_kwargs)`; `image =
build_multichannel_image(points, width, height, channels=("range",
"occupancy", "normals"), ...)` (an `(H, W, 5)` numpy array); replace
NaN with 0 (`np.nan_to_num`); convert to a `torch.float32` tensor and
permute to channel-first `(5, H, W)` (`torch.from_numpy(...).permute(2,
0, 1).float()`, `.contiguous()` after the permute since downstream
code/PyTorch generally expects contiguous tensors).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dataset.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add rangeimage/dataset.py tests/test_dataset.py
git commit -m "Add RangeImageDataset: repeated fixed-room sampling as (5,H,W) tensors"
```

---

### Task 4: `train.py` CLI training loop

**Files:**
- Create: `train.py`
- Test: `tests/test_train.py`
- Modify: `pyproject.toml` (add `tensorboard` dependency)

**Interfaces:**
- Consumes: `RangeImageAutoencoder` (Task 1), `masked_mse_loss` (Task
  2), `RangeImageDataset` (Task 3).
- Produces: `train(width=180, height=64, num_samples=32, batch_size=4,
  epochs=5, latent_channels=8, lr=1e-3, log_dir="runs",
  checkpoint_path="checkpoint.pt", seed=0) -> float` (returns the final
  epoch's mean loss); a `__main__` CLI wrapping it with the same flags,
  matching `demo.py`/`benchmark.py`'s `argparse` convention.

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

import torch

from train import train


def test_train_runs_and_logs(tmp_path):
    log_dir = tmp_path / "runs"
    checkpoint_path = tmp_path / "checkpoint.pt"

    final_loss = train(
        width=20,
        height=8,
        num_samples=4,
        batch_size=2,
        epochs=2,
        latent_channels=4,
        log_dir=str(log_dir),
        checkpoint_path=str(checkpoint_path),
        seed=0,
    )

    assert torch.isfinite(torch.tensor(final_loss))

    event_files = list(log_dir.rglob("events.out.tfevents*"))
    assert len(event_files) >= 1
    assert sum(f.stat().st_size for f in event_files) > 100

    assert checkpoint_path.exists()
    state_dict = torch.load(checkpoint_path, weights_only=True)
    assert "encoder.0.weight" in state_dict
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_train.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'train'`

- [ ] **Step 3: Add `tensorboard` to `pyproject.toml`'s `dependencies`
      list, then install it**

Run: `pip install -e .` (or the project's usual install step) after
adding the line, so the test environment actually has it.

- [ ] **Step 4: Implement `train.py`**

Resolve `device = torch.device("cuda" if torch.cuda.is_available() else
"cpu")`. Build `RangeImageDataset(width, height, num_samples,
base_seed=seed)` and a `torch.utils.data.DataLoader(dataset,
batch_size=batch_size, shuffle=True)`. Build
`RangeImageAutoencoder(in_channels=5,
latent_channels=latent_channels).to(device)` and an `Adam` optimizer at
`lr`. Open a `SummaryWriter(log_dir=log_dir)`. For each epoch, iterate
the loader: move the batch to `device`, zero gradients, forward,
`masked_mse_loss(recon, batch, batch[:, 1:2])`, backward, optimizer
step, `writer.add_scalar("loss/train", loss.item(), global_step)` each
step. After each epoch's batches: for `name, param in
model.named_parameters()`, `writer.add_histogram(f"weights/{name}",
param, epoch)` and, if `param.grad is not None`,
`writer.add_histogram(f"grads/{name}", param.grad, epoch)`; also run
one no-grad forward pass on a sample batch and log its range channel
(index 0) next to the reconstruction's range channel via
`writer.add_images` (normalize each image's values into `[0, 1]`
before logging, e.g. per-image min-max, since `add_images` expects
that range). Track the mean of that epoch's per-step losses; after all
epochs, `writer.close()`, `torch.save(model.state_dict(),
checkpoint_path)`, and return the last epoch's mean loss. Wrap in a
`argparse`-based CLI under `if __name__ == "__main__":`, flags matching
every `train()` parameter.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_train.py -v`
Expected: PASS

- [ ] **Step 6: Run the full suite**

Run: `pytest -q`
Expected: PASS, all tests green

- [ ] **Step 7: Commit**

```bash
git add train.py tests/test_train.py pyproject.toml
git commit -m "Add train.py: CLI training loop with per-epoch weight/gradient TensorBoard logging"
```
