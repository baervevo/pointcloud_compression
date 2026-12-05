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
