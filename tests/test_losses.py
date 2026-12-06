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


def test_build_valid_mask_from_occupancy_broadcasts_across_channels():
    from rangeimage.losses import build_valid_mask_from_occupancy

    batch = torch.zeros(1, 5, 2, 2)
    batch[:, 1] = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # occupancy channel
    mask = build_valid_mask_from_occupancy(batch, occupancy_idx=1)
    assert mask.shape == batch.shape
    for c in range(5):
        assert torch.equal(mask[0, c], batch[0, 1])


def test_range_normals_grad_loss_runs_with_default_normals_slice():
    # Regression test for the broken `import torch.functional as F`
    # (should be `torch.nn.functional`): the default normals_slice is
    # not None, so F.normalize must actually be callable.
    from rangeimage.losses import range_normals_grad_loss

    torch.manual_seed(0)
    recon = torch.randn(1, 5, 4, 6)
    target = torch.randn(1, 5, 4, 6)
    mask = torch.ones(1, 5, 4, 6)
    result = range_normals_grad_loss(recon, target, mask)
    assert torch.isfinite(result["loss"])
    assert "normal" in result


def test_range_normals_grad_loss_circular_width_has_no_duplicate_wraparound_edge():
    # Regression test: padding both sides before taking adjacent
    # differences counted the wraparound edge twice (W+1 diffs for W
    # columns, with the duplicate appearing at both ends of the result).
    from rangeimage.losses import range_normals_grad_loss

    width = 6
    ramp = torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width)
    recon = torch.zeros(1, 5, 1, width)
    recon[:, 0] = ramp
    target = recon.clone()
    mask = torch.ones(1, 5, 1, width)

    # A perfect match (recon == target) must give exactly zero gradient
    # loss regardless of how many times any edge is counted - construct
    # a mismatched case instead, where double-counting the wrap edge
    # would visibly change the computed average.
    target[:, 0, 0, 0] = ramp[0, 0, 0, 0] + 10.0  # mismatch only at column 0
    result = range_normals_grad_loss(recon, target, mask, normals_slice=None)
    # With width=6 and a mismatch at exactly one column, a correct
    # (non-duplicating) circular diff touches that column in exactly 2
    # of 6 total wraparound edges (its left and right neighbor edges);
    # duplicating the wrap edge would either over- or under-count this.
    expected_dx_errors = 2 * 10.0  # both edges touching column 0 differ by 10
    expected_dx_loss = expected_dx_errors / width  # 6 total circular edges
    assert torch.isclose(result["grad"], torch.tensor(expected_dx_loss) * 0.5, atol=1e-5)
