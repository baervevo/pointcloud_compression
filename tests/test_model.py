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
