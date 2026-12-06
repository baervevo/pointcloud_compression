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
    first_conv = model.encoder[0].conv
    assert first_conv.weight.grad is not None
    assert torch.any(first_conv.weight.grad != 0)


def test_wrap_aware_conv_is_circular_on_width_not_height():
    # Azimuth (width) genuinely wraps at 360 degrees; elevation (height)
    # does not. A horizontal roll of the input must produce the exact
    # same roll of the output (true circular convolution); the analogous
    # vertical roll must NOT, since height uses ordinary zero padding.
    from model.rangeimage_autoencoder import WrapAwareConv2d

    torch.manual_seed(0)
    conv = WrapAwareConv2d(1, 1, kernel_size=3)
    x = torch.randn(1, 1, 8, 10)

    y = conv(x)
    y_from_width_roll = conv(torch.roll(x, shifts=3, dims=-1))
    assert torch.allclose(y_from_width_roll, torch.roll(y, shifts=3, dims=-1), atol=1e-6)

    y_from_height_roll = conv(torch.roll(x, shifts=3, dims=-2))
    assert not torch.allclose(y_from_height_roll, torch.roll(y, shifts=3, dims=-2), atol=1e-6)


def test_wrap_aware_conv_differs_from_plain_zero_padded_conv():
    # Sanity check that the property above actually distinguishes
    # circular from zero padding: a plain zero-padded Conv2d sharing the
    # exact same weights must NOT satisfy the width-roll equivariance
    # (its edge columns see fabricated zeros instead of the wrapped-
    # around real neighbor, so shifting breaks the equality there).
    from model.rangeimage_autoencoder import WrapAwareConv2d

    torch.manual_seed(0)
    wrap_conv = WrapAwareConv2d(1, 1, kernel_size=3)
    plain_conv = torch.nn.Conv2d(1, 1, kernel_size=3, padding=1)
    plain_conv.weight.data.copy_(wrap_conv.conv.weight.data)
    plain_conv.bias.data.copy_(wrap_conv.conv.bias.data)

    x = torch.randn(1, 1, 8, 10)
    y = plain_conv(x)
    y_from_width_roll = plain_conv(torch.roll(x, shifts=3, dims=-1))
    assert not torch.allclose(y_from_width_roll, torch.roll(y, shifts=3, dims=-1), atol=1e-6)
