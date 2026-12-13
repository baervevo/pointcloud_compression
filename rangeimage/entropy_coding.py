"""Static-histogram arithmetic coding: a real, lossless bitstream over a
quantized latent tensor, so compression claims rest on actual measured
bytes rather than a theoretical entropy estimate.

Uses one arbitrary-precision (Python `int`) interval for the whole
message rather than the classic incrementally-renormalizing bit-emitting
coder: the renormalizing form is the standard choice for streaming large
messages with fixed-width registers, but its carry propagation and
bit-stuffing logic is a well-known source of subtle bugs. At the sizes
this project's latents reach (thousands, not millions, of symbols),
Python's native bignums make the non-renormalizing form just as correct
and simple to verify, at the cost of the final integer's bit-length
growing with the message (still cheap at this scale; see `_bash` timing
in the design notes for real model latents).
"""

from __future__ import annotations

import bisect
import math

import numpy as np
import torch
import tqdm

_SAFETY_MARGIN_BITS = 64


def quantize(latent: torch.Tensor, step: float = 1.0) -> np.ndarray:
    """Round `latent` to the nearest multiple of `step`, scaled down to
    plain integer symbol indices (e.g. `quantize([0.6], step=1.0) ->
    [1]`, `quantize([1.0], step=0.5) -> [2]`) ready for entropy coding.
    """
    symbols = torch.round(latent / step).to(torch.int64)
    return symbols.detach().cpu().numpy().ravel()


def dequantize(symbols: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Inverse of `quantize`: symbol indices back to physical values."""
    return symbols.astype(np.float64) * step


def build_histogram(symbols: np.ndarray) -> dict[int, int]:
    """Frequency count per distinct symbol value."""
    unique, counts = np.unique(symbols, return_counts=True)
    return {int(s): int(c) for s, c in zip(unique, counts)}


class _CumulativeFrequencyTable:
    """Sorted symbol -> cumulative-count range, for arithmetic coding."""

    def __init__(self, histogram: dict[int, int]):
        self.symbols = sorted(histogram)
        self.total = sum(histogram.values())
        self._index_of = {s: i for i, s in enumerate(self.symbols)}
        self._cum_low: list[int] = []
        self._cum_high: list[int] = []
        cumulative = 0
        for symbol in self.symbols:
            self._cum_low.append(cumulative)
            cumulative += histogram[symbol]
            self._cum_high.append(cumulative)

    def range_for(self, symbol: int) -> tuple[int, int]:
        index = self._index_of[symbol]
        return self._cum_low[index], self._cum_high[index]

    def symbol_for_scaled_value(self, value: int) -> int:
        index = bisect.bisect_right(self._cum_high, value)
        return self.symbols[index]


def _precision_bits(n_symbols: int, histogram: dict[int, int]) -> int:
    """A provably sufficient interval width, independent of symbol order.

    The worst-case information content of any length-`n_symbols`
    sequence drawn from this histogram's alphabet is bounded by always
    picking the rarest symbol: `n_symbols * log2(total / min_count)`
    bits. Adding a fixed safety margin keeps the interval from ever
    collapsing to zero width before every symbol is processed. Rounded
    up to a whole byte so `encode`/`decode` can agree on how many bits
    a trimmed output's byte length removed, without transmitting that
    count separately (see `encode`'s trimming step).
    """
    total = sum(histogram.values())
    min_count = min(histogram.values())
    worst_case_bits_per_symbol = math.log2(total / min_count) if min_count < total else 0.0
    raw_bits = math.ceil(n_symbols * worst_case_bits_per_symbol) + _SAFETY_MARGIN_BITS
    return ((raw_bits + 7) // 8) * 8


def encode(symbols: np.ndarray, histogram: dict[int, int]) -> bytes:
    """Arithmetic-encode `symbols` into a lossless byte string.

    `decode(encode(symbols, histogram), histogram, len(symbols)) ==
    list(symbols)` for any `symbols` drawn from `histogram`'s alphabet.
    """
    table = _CumulativeFrequencyTable(histogram)
    n_bits = _precision_bits(len(symbols), histogram)
    low, high = 0, 1 << n_bits

    for symbol in tqdm.tqdm(symbols, desc="Entropy-coding: encoding", leave=False):
        symbol_low, symbol_high = table.range_for(int(symbol))
        span = high - low
        high = low + span * symbol_high // table.total
        low = low + span * symbol_low // table.total

    # Trim to the minimal byte-aligned prefix that still identifies a
    # point inside [low, high): this is where the actual compression
    # happens. A fixed-width `n_bits` output (the worst-case precision
    # budget reserved up front) would be correct but wouldn't compress
    # at all - it ignores how far the interval actually narrowed, which
    # is exactly what tracks the sequence's real information content.
    # The shift must land on a byte boundary (a multiple of 8) so
    # `decode` can recover the exact same shift purely from `len(data)`,
    # without this function transmitting it separately.
    span = high - low
    max_shift = span.bit_length() - 1  # largest power of 2 that fits in span
    shift = (max_shift // 8) * 8
    candidate = ((low + (1 << shift) - 1) >> shift) << shift  # low, rounded up to a multiple of 2**shift
    value = candidate >> shift
    n_bytes = (n_bits - shift) // 8
    return value.to_bytes(n_bytes, byteorder="big")


def decode(data: bytes, histogram: dict[int, int], n_symbols: int) -> list[int]:
    """Inverse of `encode`."""
    table = _CumulativeFrequencyTable(histogram)
    n_bits = _precision_bits(n_symbols, histogram)
    shift = n_bits - len(data) * 8
    code = int.from_bytes(data, byteorder="big") << shift
    low, high = 0, 1 << n_bits

    symbols = []
    for _ in tqdm.tqdm(range(n_symbols), desc="Entropy-coding: decoding", leave=False):
        span = high - low
        scaled_value = (code - low) * table.total // span
        symbol = table.symbol_for_scaled_value(scaled_value)
        symbol_low, symbol_high = table.range_for(symbol)
        high = low + span * symbol_high // table.total
        low = low + span * symbol_low // table.total
        symbols.append(symbol)

    return symbols


def measure_bits_per_pixel(
    latent: torch.Tensor, image_height: int, image_width: int, step: float = 1.0
) -> dict[str, float | int | bool]:
    """Quantize, entropy-encode, and measure `latent`'s real compressed
    size - verifying losslessness via an actual decode round-trip, not
    just reporting a theoretical entropy estimate.

    `bits_per_pixel` is relative to the *original* image resolution
    (`image_height * image_width`), the standard image-compression
    convention, not the latent's own (smaller) spatial resolution.
    """
    symbols = quantize(latent, step=step)
    histogram = build_histogram(symbols)
    encoded = encode(symbols, histogram)
    decoded = decode(encoded, histogram, len(symbols))
    lossless_verified = decoded == symbols.tolist()

    total_bits = len(encoded) * 8
    n_pixels = image_height * image_width
    return {
        "n_symbols": len(symbols),
        "n_distinct_symbols": len(histogram),
        "encoded_bytes": len(encoded),
        "bits_per_pixel": total_bits / n_pixels,
        "bits_per_latent_element": total_bits / len(symbols),
        "lossless_verified": lossless_verified,
    }
