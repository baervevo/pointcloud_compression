"""Training loop for RangeImageAutoencoder, built to make weight and
gradient behavior visible, not just the loss curve.

Every epoch, logs to TensorBoard:
- the running scalar training loss (every step)
- the epoch-mean training loss and a held-out validation loss (once per
  epoch, same objective, same `_compute_loss`), so overfitting shows up
  directly as a widening gap between them
- a histogram of every trainable parameter (weight and bias) per layer
- a histogram of every parameter's gradient per layer
- a sample's range channel next to its current reconstruction

Usage: ``python train.py [--epochs 10] [--log-dir runs] ...``
"""

from __future__ import annotations

import argparse
import itertools

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import tqdm

from model.rangeimage_autoencoder import RangeImageAutoencoder
from rangeimage.dataset import RangeImageDataset
from rangeimage.entropy_coding import measure_bits_per_pixel
from rangeimage.losses import build_valid_mask_from_occupancy, masked_mse_loss, range_normals_grad_loss
from rangeimage.terrain_dataset import TerrainRangeImageDataset


# Validation data reuses the training geometry (synthetic room, or terrain
# driving-path poses) with an unseen noise/outlier realization - offset far
# enough from any realistic `num_samples`/path length that the two seed
# ranges never overlap.
VALIDATION_SEED_OFFSET = 1_000_000
_MAX_VALIDATION_BATCHES = 4


def _normalize_for_display(image: torch.Tensor) -> torch.Tensor:
    """Per-image min-max normalize to [0, 1] for TensorBoard image logging."""
    low = image.amin(dim=(-2, -1), keepdim=True)
    high = image.amax(dim=(-2, -1), keepdim=True)
    span = (high - low).clamp(min=1e-6)
    return (image - low) / span


def _compute_loss(
    model: RangeImageAutoencoder, batch: torch.Tensor, loss_fn: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Forward `batch` and compute `loss_fn`'s loss - shared by the
    training step and per-epoch validation so both measure the same
    objective.
    """
    recon, _ = model(batch)
    if loss_fn == "masked_mse":
        mask = batch[:, 1:2]
        loss = masked_mse_loss(recon, batch, mask)
        sub_losses = {}
    elif loss_fn == "range_normals_grad":
        mask = build_valid_mask_from_occupancy(batch)
        result = range_normals_grad_loss(recon, batch, mask)
        loss = result["loss"]
        sub_losses = {k: v for k, v in result.items() if k not in ("loss", "total")}
    else:
        raise ValueError(f"Unknown loss_fn: {loss_fn!r}")
    return loss, sub_losses


def train(
    width: int = 180,
    height: int = 64,
    num_samples: int = 128,
    batch_size: int = 4,
    epochs: int = 5,
    latent_channels: int = 8,
    lr: float = 1e-3,
    log_dir: str = "runs",
    checkpoint_path: str = "checkpoint.pt",
    seed: int = 0,
    worlds: tuple[str, ...] | None = None,
    terrain_step: float = 2.0,
    loss_fn: str = "masked_mse",
) -> float:
    """Train the autoencoder; returns the final epoch's mean loss.

    `worlds`, if given, swaps the synthetic-room `RangeImageDataset` for
    `TerrainRangeImageDataset` over those real Gazebo terrain worlds -
    same `(5, H, W)` tensor shape either way, so nothing else about the
    training loop changes. `num_samples` is ignored for terrain data:
    the dataset's length is the concatenated driving paths' length.

    `loss_fn` chooses between `"masked_mse"` (default, plain per-pixel
    MSE over occupied positions) and `"range_normals_grad"` (adds range
    gradient-matching and a cosine loss on the normals channels,
    weighted more heavily toward getting edges/surface orientation
    right rather than only minimizing raw per-pixel error).
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if worlds is not None:
        dataset = TerrainRangeImageDataset(worlds, width, height, base_seed=seed, step=terrain_step)
    else:
        dataset = RangeImageDataset(width, height, num_samples, base_seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    visualization_batch = next(iter(DataLoader(dataset, batch_size=batch_size))).to(device)

    if worlds is not None:
        val_dataset = TerrainRangeImageDataset(
            worlds, width, height, base_seed=seed + VALIDATION_SEED_OFFSET, step=terrain_step
        )
    else:
        val_dataset = RangeImageDataset(
            width, height, min(num_samples, 32), base_seed=seed + VALIDATION_SEED_OFFSET
        )
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model = RangeImageAutoencoder(in_channels=5, latent_channels=latent_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    writer = SummaryWriter(log_dir=log_dir)

    global_step = 0
    final_epoch_loss = float("nan")
    total_steps = epochs * len(loader)

    with tqdm.tqdm(total=total_steps, desc="Training", unit="step") as progress:
        for epoch in range(epochs):
            epoch_losses = []
            for batch in loader:
                batch = batch.to(device)

                optimizer.zero_grad()
                loss, sub_losses = _compute_loss(model, batch, loss_fn)

                loss.backward()
                optimizer.step()

                loss_value = loss.item()
                writer.add_scalar("loss/train", loss_value, global_step)
                for name, value in sub_losses.items():
                    writer.add_scalar(f"loss/{name}", value.item(), global_step)
                epoch_losses.append(loss_value)
                global_step += 1
                progress.set_postfix(epoch=f"{epoch + 1}/{epochs}", loss=f"{loss_value:.4f}")
                progress.update(1)

            epoch_mean_loss = sum(epoch_losses) / len(epoch_losses)
            writer.add_scalar("loss/train_epoch", epoch_mean_loss, epoch)

            for name, param in model.named_parameters():
                writer.add_histogram(f"weights/{name}", param, epoch)
                if param.grad is not None:
                    writer.add_histogram(f"grads/{name}", param.grad, epoch)

            model.eval()
            val_losses = []
            with torch.no_grad():
                for val_batch in itertools.islice(val_loader, _MAX_VALIDATION_BATCHES):
                    val_batch = val_batch.to(device)
                    val_loss, _ = _compute_loss(model, val_batch, loss_fn)
                    val_losses.append(val_loss.item())
            model.train()
            writer.add_scalar("loss/val", sum(val_losses) / len(val_losses), epoch)

            with torch.no_grad():
                sample_recon, _ = model(visualization_batch)
            writer.add_images(
                "reconstruction/range_original",
                _normalize_for_display(visualization_batch[:, 0:1]),
                epoch,
            )
            writer.add_images(
                "reconstruction/range_reconstructed",
                _normalize_for_display(sample_recon[:, 0:1]),
                epoch,
            )

            final_epoch_loss = epoch_mean_loss

    with torch.no_grad():
        _, final_latent = model(visualization_batch)
    bpp_result = measure_bits_per_pixel(final_latent, image_height=height, image_width=width)
    writer.add_scalar("compression/bits_per_pixel", bpp_result["bits_per_pixel"], epochs)

    writer.close()
    torch.save(model.state_dict(), checkpoint_path)

    return final_epoch_loss


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=180)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-dir", default="runs")
    parser.add_argument("--checkpoint-path", default="checkpoint.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--worlds",
        nargs="+",
        default=None,
        help="Real Gazebo terrain worlds to train on instead of the synthetic room "
        "(e.g. --worlds erc2026 arch2025). Requires ~/git/core/gazebo_simulation.",
    )
    parser.add_argument(
        "--terrain-step",
        type=float,
        default=2.0,
        help="Driving-path waypoint spacing in meters for --worlds; smaller gives "
        "more, denser samples per world (ignored for the synthetic room).",
    )
    parser.add_argument(
        "--loss",
        choices=("masked_mse", "range_normals_grad"),
        default="masked_mse",
        help="masked_mse: plain per-pixel MSE over occupied positions. "
        "range_normals_grad: adds range gradient-matching and a cosine "
        "loss on the normals channels.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    final_loss = train(
        width=args.width,
        height=args.height,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        epochs=args.epochs,
        latent_channels=args.latent_channels,
        lr=args.lr,
        log_dir=args.log_dir,
        checkpoint_path=args.checkpoint_path,
        seed=args.seed,
        worlds=tuple(args.worlds) if args.worlds else None,
        terrain_step=args.terrain_step,
        loss_fn=args.loss,
    )
    print(f"Final epoch mean loss: {final_loss:.6f}")
    print(f"TensorBoard logs: {args.log_dir} (see compression/bits_per_pixel for the real, measured entropy-coded rate)")
    print(f"Checkpoint saved: {args.checkpoint_path}")
