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
