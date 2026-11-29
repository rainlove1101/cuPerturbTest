"""Small CPU mirror of Philox4x32-10 for deterministic validation."""

from __future__ import annotations

import numpy as np

_M0 = np.uint64(0xD2511F53)
_M1 = np.uint64(0xCD9E8D57)
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF


def derive_philox_key(seed: int, stream_id: int) -> int:
    """Mix a guide/assignment stream identifier into a 64-bit Philox key."""
    value = (int(stream_id) + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    value ^= value >> 31
    return (int(seed) ^ value) & _MASK64


def philox4x32_10_words(
    seed: int, sample_index: int | np.ndarray, cell_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Philox words for counter=(cell_lo,cell_hi,sample_lo,sample_hi)."""
    cells = np.asarray(cell_indices, dtype=np.uint64)
    samples = np.asarray(sample_index, dtype=np.uint64)
    cells, samples = np.broadcast_arrays(cells, samples)
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    c0 = (cells & np.uint64(_MASK32)).astype(np.uint32)
    c1 = (cells >> np.uint64(32)).astype(np.uint32)
    c2 = (samples & np.uint64(_MASK32)).astype(np.uint32)
    c3 = (samples >> np.uint64(32)).astype(np.uint32)
    k0 = seed & _MASK32
    k1 = seed >> 32
    for _ in range(10):
        product0 = c0.astype(np.uint64) * _M0
        product1 = c2.astype(np.uint64) * _M1
        high0 = (product0 >> np.uint64(32)).astype(np.uint32)
        high1 = (product1 >> np.uint64(32)).astype(np.uint32)
        low0 = product0.astype(np.uint32)
        low1 = product1.astype(np.uint32)
        c0, c1, c2, c3 = (
            high1 ^ c1 ^ np.uint32(k0),
            low1,
            high0 ^ c3 ^ np.uint32(k1),
            low0,
        )
        k0 = (k0 + _W0) & _MASK32
        k1 = (k1 + _W1) & _MASK32
    return c0, c1, c2, c3


def philox_uniforms(seed: int, sample_index: int, cell_indices: np.ndarray) -> np.ndarray:
    """Map the first Philox word to an open-bin-center uniform in (0, 1)."""
    first_word = philox4x32_10_words(seed, sample_index, cell_indices)[0]
    return (first_word.astype(np.float64) + 0.5) / 4294967296.0


def philox_bounded_uint32(
    seed: int,
    sample_indices: np.ndarray,
    item_index: int,
    bound: int,
) -> np.ndarray:
    """Generate unbiased integers in [0, bound) with Lemire rejection."""
    bound = int(bound)
    if bound < 1 or bound > 0xFFFFFFFF:
        raise ValueError("bound must be between 1 and 2^32-1")
    samples = np.asarray(sample_indices, dtype=np.uint64)
    output = np.empty(samples.shape, dtype=np.uint32)
    pending = np.ones(samples.shape, dtype=bool)
    threshold = ((1 << 32) - bound) % bound
    attempt = 0
    while np.any(pending):
        attempt_seed = (int(seed) + attempt * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        words = philox4x32_10_words(
            attempt_seed,
            samples[pending],
            np.full(np.count_nonzero(pending), item_index, dtype=np.uint64),
        )[0]
        product = words.astype(np.uint64) * np.uint64(bound)
        low = (product & np.uint64(_MASK32)).astype(np.uint32)
        accepted = low >= threshold
        pending_positions = np.flatnonzero(pending)
        output.flat[pending_positions[accepted]] = (product[accepted] >> np.uint64(32)).astype(
            np.uint32
        )
        pending.flat[pending_positions[accepted]] = False
        attempt += 1
    return output


def low_moi_reservoirs_cpu(
    n_cells: int,
    n_treated: int,
    B: int,
    seed: int,
    sample_start: int = 0,
) -> np.ndarray:
    """Generate exact fixed-size samples with counter-addressed reservoir sampling."""
    n_cells, n_treated, B = int(n_cells), int(n_treated), int(B)
    if not (n_cells >= n_treated >= 1 and B >= 1 and n_cells <= 0xFFFFFFFF):
        raise ValueError("Require 2^32 > n_cells >= n_treated >= 1 and B >= 1")
    reservoirs = np.tile(np.arange(n_treated, dtype=np.int32), (B, 1))
    samples = np.arange(sample_start, sample_start + B, dtype=np.uint64)
    for item in range(n_treated, n_cells):
        positions = philox_bounded_uint32(seed, samples, item, item + 1)
        replacing = np.flatnonzero(positions < n_treated)
        reservoirs[replacing, positions[replacing]] = item
    return reservoirs
