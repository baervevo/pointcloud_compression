from pathlib import Path

import pytest
import torch

from rangeimage.terrain import DEFAULT_GAZEBO_SIMULATION_ROOT
from train import train

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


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
    assert "encoder.0.conv.weight" in state_dict


def test_train_logs_real_bits_per_pixel(tmp_path):
    from tensorboard.backend.event_processing import event_accumulator

    log_dir = tmp_path / "runs"
    train(
        width=20,
        height=8,
        num_samples=4,
        batch_size=2,
        epochs=2,
        latent_channels=4,
        log_dir=str(log_dir),
        checkpoint_path=str(tmp_path / "checkpoint.pt"),
        seed=0,
    )

    ea = event_accumulator.EventAccumulator(str(log_dir))
    ea.Reload()
    bpp_events = ea.Scalars("compression/bits_per_pixel")
    assert len(bpp_events) == 1
    assert bpp_events[0].value > 0


def test_train_runs_with_range_normals_grad_loss(tmp_path):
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
        loss_fn="range_normals_grad",
    )

    assert torch.isfinite(torch.tensor(final_loss))
    event_files = list(log_dir.rglob("events.out.tfevents*"))
    assert len(event_files) >= 1


@requires_gazebo_simulation
def test_train_runs_with_terrain_worlds(tmp_path):
    log_dir = tmp_path / "runs"
    checkpoint_path = tmp_path / "checkpoint.pt"

    final_loss = train(
        width=20,
        height=8,
        batch_size=2,
        epochs=2,
        latent_channels=4,
        log_dir=str(log_dir),
        checkpoint_path=str(checkpoint_path),
        seed=0,
        worlds=("erc2026",),
    )

    assert torch.isfinite(torch.tensor(final_loss))
    assert checkpoint_path.exists()


def test_train_logs_same_visualization_sample_every_epoch(tmp_path):
    # Watching reconstruction quality improve requires watching the
    # *same* input across epochs - a reshuffled sample every epoch
    # makes it impossible to tell real improvement from an easier or
    # harder random draw.
    from tensorboard.backend.event_processing import event_accumulator

    log_dir = tmp_path / "runs"
    train(
        width=20,
        height=8,
        num_samples=16,  # >> batch_size: a coincidental identical
        batch_size=2,  # reshuffled batch would be astronomically rare
        epochs=3,
        latent_channels=4,
        log_dir=str(log_dir),
        checkpoint_path=str(tmp_path / "checkpoint.pt"),
        seed=0,
    )

    ea = event_accumulator.EventAccumulator(
        str(log_dir), size_guidance={"images": 0}
    )
    ea.Reload()
    images = ea.Images("reconstruction/range_original")
    assert len(images) == 3
    payloads = {img.encoded_image_string for img in images}
    assert len(payloads) == 1, "the logged input sample changed across epochs"


def test_train_is_reproducible_with_same_seed(tmp_path):
    kwargs = dict(
        width=20,
        height=8,
        num_samples=8,
        batch_size=2,
        epochs=2,
        latent_channels=4,
        seed=0,
    )
    loss_a = train(
        log_dir=str(tmp_path / "runs_a"),
        checkpoint_path=str(tmp_path / "ckpt_a.pt"),
        **kwargs,
    )
    loss_b = train(
        log_dir=str(tmp_path / "runs_b"),
        checkpoint_path=str(tmp_path / "ckpt_b.pt"),
        **kwargs,
    )
    assert loss_a == loss_b

    state_a = torch.load(tmp_path / "ckpt_a.pt", weights_only=True)
    state_b = torch.load(tmp_path / "ckpt_b.pt", weights_only=True)
    for key in state_a:
        assert torch.equal(state_a[key], state_b[key]), key
