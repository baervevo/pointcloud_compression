"""Masked reconstruction loss: errors at unoccupied pixels never count.

A range image's empty pixels are genuinely undefined, not "zero" - a
plain MSE over a NaN-filled-with-0 tensor would train a network to
predict 0 across large empty regions, which is learnable but wrong.
`mask` (the occupancy channel) excludes those positions from the loss
entirely.
"""

from __future__ import annotations

import torch


def masked_mse_loss(
    recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean squared error over only the positions where `mask` is 1.

    `mask` broadcasts against `recon`/`target` (e.g. a single-channel
    mask against a multi-channel tensor applies to every channel
    equally). Returns a finite scalar even for an all-zero mask (the
    denominator is clamped to at least 1).
    """
    squared_error = (recon - target) ** 2 * mask
    return squared_error.sum() / mask.sum().clamp(min=1)
