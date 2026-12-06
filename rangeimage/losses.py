"""Masked reconstruction loss: errors at unoccupied pixels never count.

A range image's empty pixels are genuinely undefined, not "zero" - a
plain MSE over a NaN-filled-with-0 tensor would train a network to
predict 0 across large empty regions, which is learnable but wrong.
`mask` (the occupancy channel) excludes those positions from the loss
entirely.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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


def build_valid_mask_from_target(target_chw: torch.Tensor) -> torch.Tensor:
    """target_chw: (B, C, H, W) float tensor where NaNs mark invalid/unobserved entries.

    Only useful on a tensor that still has its NaNs - both dataset
    classes in this project (`RangeImageDataset`, `TerrainRangeImageDataset`)
    already replace NaN with 0.0 inside `__getitem__`, so this always
    reports "100% valid" on their output regardless of true occupancy.
    Use `build_valid_mask_from_occupancy` on those tensors instead.
    """
    return (~torch.isnan(target_chw)).to(dtype=target_chw.dtype)


def build_valid_mask_from_occupancy(
    batch_chw: torch.Tensor, occupancy_idx: int = 1
) -> torch.Tensor:
    """A full `(B, C, H, W)` validity mask, broadcasting the single
    occupancy channel (1.0 = observed, 0.0 = empty) across every
    channel - the source of truth for validity on the already-NaN-
    sanitized tensors this project's datasets actually produce (unlike
    `build_valid_mask_from_target`, which needs NaNs that are already
    gone by the time a batch reaches a loss function here).
    """
    occupancy = batch_chw[:, occupancy_idx : occupancy_idx + 1]
    return occupancy.expand_as(batch_chw)


def sanitize_for_input(tensor_chw: torch.Tensor) -> torch.Tensor:
    """Replace NaNs with 0.0 for network input; pair with explicit validity masks."""
    return torch.nan_to_num(tensor_chw, nan=0.0, posinf=0.0, neginf=0.0)


def range_normals_grad_loss(
    recon: torch.Tensor,
    target_clean: torch.Tensor,
    valid_mask: torch.Tensor,
    range_idx: int = 0,
    normals_slice: slice | None = slice(2, 5),
    grad_weight: float = 0.25,
    normal_weight: float = 0.2,
    circular_width: bool = True,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """
    recon, target_clean, valid_mask: (B, C, H, W)
    target_clean should already have NaNs replaced (e.g. 0.0) while valid_mask
    tracks where each channel is actually valid (1.0 = valid, 0.0 = invalid).
    """
    # 1. Masked MSE over valid entries across all channels
    mse_num = ((recon - target_clean) ** 2 * valid_mask).sum()
    mse_den = valid_mask.sum().clamp_min(eps)
    mse_loss = mse_num / mse_den

    # 2. Masked horizontal & vertical range gradient loss
    r_pred = recon[:, range_idx : range_idx + 1]
    r_targ = target_clean[:, range_idx : range_idx + 1]
    r_mask = valid_mask[:, range_idx : range_idx + 1]

    if circular_width:
        # Pad one side only (wrap the first column onto the end): W+1
        # values whose W adjacent differences are exactly the ring's W
        # edges, each counted once. Padding both sides here would
        # double-count the wraparound edge instead of adding a new one.
        r_pred_pad_w = torch.cat([r_pred, r_pred[:, :, :, :1]], dim=-1)
        r_targ_pad_w = torch.cat([r_targ, r_targ[:, :, :, :1]], dim=-1)
        m_pad_w = torch.cat([r_mask, r_mask[:, :, :, :1]], dim=-1)
        dx_pred = r_pred_pad_w[:, :, :, 1:] - r_pred_pad_w[:, :, :, :-1]
        dx_targ = r_targ_pad_w[:, :, :, 1:] - r_targ_pad_w[:, :, :, :-1]
        dx_mask = m_pad_w[:, :, :, 1:] * m_pad_w[:, :, :, :-1]
    else:
        dx_pred = r_pred[:, :, :, 1:] - r_pred[:, :, :, :-1]
        dx_targ = r_targ[:, :, :, 1:] - r_targ[:, :, :, :-1]
        dx_mask = r_mask[:, :, :, 1:] * r_mask[:, :, :, :-1]

    dy_pred = r_pred[:, :, 1:, :] - r_pred[:, :, :-1, :]
    dy_targ = r_targ[:, :, 1:, :] - r_targ[:, :, :-1, :]
    dy_mask = r_mask[:, :, 1:, :] * r_mask[:, :, :-1, :]

    dx_loss = ((dx_pred - dx_targ).abs() * dx_mask).sum() / dx_mask.sum().clamp_min(eps)
    dy_loss = ((dy_pred - dy_targ).abs() * dy_mask).sum() / dy_mask.sum().clamp_min(eps)
    grad_loss = 0.5 * (dx_loss + dy_loss)

    total = mse_loss + grad_weight * grad_loss
    logs = {"mse": mse_loss.detach(), "grad": grad_loss.detach()}

    # 3. Optional cosine loss on normals (where all 3 normal components are valid)
    if normals_slice is not None:
        n_pred = recon[:, normals_slice]
        n_targ = target_clean[:, normals_slice]
        n_mask = valid_mask[:, normals_slice].all(dim=1, keepdim=True).to(dtype=recon.dtype)

        n_pred_unit = F.normalize(n_pred, dim=1, eps=1e-6)
        n_targ_unit = F.normalize(n_targ, dim=1, eps=1e-6)
        cos_sim = (n_pred_unit * n_targ_unit).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
        cos_err = (1.0 - cos_sim) * n_mask
        normal_loss = cos_err.sum() / n_mask.sum().clamp_min(eps)

        total = total + normal_weight * normal_loss
        logs["normal"] = normal_loss.detach()

    logs["total"] = total.detach()
    return {"loss": total, **logs}
