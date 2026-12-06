import math

import numpy as np
import torch

from rangeimage.entropy_coding import (
    build_histogram,
    decode,
    encode,
    measure_bits_per_pixel,
    quantize,
)


def test_quantize_rounds_to_nearest_integer_bin():
    latent = torch.tensor([0.1, 0.4, 0.6, -0.9, 2.5])
    symbols = quantize(latent, step=1.0)
    assert symbols.tolist() == [0, 0, 1, -1, 2]  # banker's rounding: 2.5 -> 2


def test_quantize_scales_by_step():
    latent = torch.tensor([0.0, 0.5, 1.0, 1.5])
    symbols = quantize(latent, step=0.5)
    assert symbols.tolist() == [0, 1, 2, 3]


def test_build_histogram_counts_each_distinct_symbol():
    symbols = np.array([1, 1, 2, 3, 3, 3])
    histogram = build_histogram(symbols)
    assert histogram == {1: 2, 2: 1, 3: 3}


def test_encode_decode_round_trip_small_sequence():
    symbols = np.array([1, 1, 2, 3, 3, 3, 1, 2])
    histogram = build_histogram(symbols)
    encoded = encode(symbols, histogram)
    decoded = decode(encoded, histogram, len(symbols))
    assert decoded == symbols.tolist()


def test_encode_decode_round_trip_single_symbol_histogram():
    # Degenerate zero-entropy case: every symbol identical.
    symbols = np.array([5, 5, 5, 5])
    histogram = build_histogram(symbols)
    encoded = encode(symbols, histogram)
    decoded = decode(encoded, histogram, len(symbols))
    assert decoded == symbols.tolist()


def test_encode_decode_round_trip_negative_symbols():
    symbols = np.array([-3, -1, 0, 2, -3, -3, 5])
    histogram = build_histogram(symbols)
    encoded = encode(symbols, histogram)
    decoded = decode(encoded, histogram, len(symbols))
    assert decoded == symbols.tolist()


def test_peaked_distribution_compresses_more_than_uniform():
    # Same alphabet size and symbol count, but one is heavily skewed
    # (low entropy) and the other close to uniform (high entropy) - a
    # real entropy coder must produce fewer bits for the skewed one.
    rng = np.random.default_rng(0)
    peaked = rng.choice([0, 1, 2, 3], size=2000, p=[0.94, 0.02, 0.02, 0.02])
    uniform = rng.choice([0, 1, 2, 3], size=2000, p=[0.25, 0.25, 0.25, 0.25])

    peaked_bytes = len(encode(peaked, build_histogram(peaked)))
    uniform_bytes = len(encode(uniform, build_histogram(uniform)))
    assert peaked_bytes < uniform_bytes


def test_measure_bits_per_pixel_on_real_model_latent():
    from model.rangeimage_autoencoder import RangeImageAutoencoder

    torch.manual_seed(0)
    model = RangeImageAutoencoder(in_channels=5, latent_channels=8)
    x = torch.randn(1, 5, 64, 180)
    _, latent = model(x)

    result = measure_bits_per_pixel(latent, image_height=64, image_width=180, step=0.1)

    assert result["lossless_verified"] is True
    assert result["bits_per_pixel"] > 0
    assert math.isfinite(result["bits_per_pixel"])
    # Sanity bound: encoding noise-like float data can't come out
    # *more* compact than one byte per original latent element's worth
    # of raw entropy would roughly suggest - a wildly wrong number
    # (e.g. 0 or thousands of bpp) signals a broken encoder, not a
    # precise accuracy claim about any particular ratio.
    assert 0 < result["bits_per_pixel"] < 32
