"""Bit-packing of non-negative integers into 64-bit words (NumPy).

Format (the generated kernels read exactly this):

- Value ``i`` at width ``w`` occupies bits ``[i*w, i*w + w)`` of the buffer,
  least-significant bit first, so it may straddle two neighbouring words.
- The buffer ends with one extra zero word, so reading ``words[k]`` and
  ``words[k + 1]`` is always in bounds for any value.
- Width 0 means every value is 0 and no data bits are stored.
"""

from __future__ import annotations

import numpy as np

MAX_WIDTH = 32


def width_for(max_value: int) -> int:
    """Smallest width that can hold every value in ``[0, max_value]``."""
    if max_value < 0:
        raise ValueError("values must be non-negative")
    return int(max_value).bit_length()


def packed_words(n: int, width: int) -> int:
    """Length in words of the buffer for ``n`` values, padding included."""
    return max((n * width + 63) // 64, 1) + 1


def _check_width(width: int) -> None:
    if not 0 <= width <= MAX_WIDTH:
        raise ValueError(f"width must be between 0 and {MAX_WIDTH}, got {width}")


def pack(values, width: int) -> np.ndarray:
    """Pack non-negative integers below ``2**width`` into uint64 words."""
    _check_width(width)
    vals = np.ascontiguousarray(values, dtype=np.uint64)
    n = vals.size
    out = np.zeros(packed_words(n, width), dtype=np.uint64)
    if n == 0:
        return out
    if int(vals.max()) >> width:
        raise ValueError(f"value {int(vals.max())} does not fit in {width} bits")
    if width == 0:
        return out

    # 64 values fill exactly `width` words, so the layout repeats every 64
    # values. Handle the 64 positions one at a time, each across all blocks.
    nblocks = (n + 63) // 64
    padded = np.zeros(nblocks * 64, dtype=np.uint64)
    padded[:n] = vals
    blocks = padded.reshape(nblocks, 64)
    packed = np.zeros((nblocks, width), dtype=np.uint64)
    for j in range(64):
        word, shift = divmod(j * width, 64)
        packed[:, word] |= blocks[:, j] << np.uint64(shift)
        if shift + width > 64:  # the value crosses into the next word
            packed[:, word + 1] |= blocks[:, j] >> np.uint64(64 - shift)
    used = (n * width + 63) // 64
    out[:used] = packed.reshape(-1)[:used]
    return out


def unpack_at(words: np.ndarray, width: int, index) -> np.ndarray:
    """Read the values at the given row positions.

    Uses the same branch-free two-word read as the generated kernels.
    """
    _check_width(width)
    idx = np.asarray(index, dtype=np.uint64)
    if width == 0:
        return np.zeros(idx.shape, dtype=np.uint64)
    bit = idx * np.uint64(width)
    word = (bit >> np.uint64(6)).astype(np.intp)
    shift = bit & np.uint64(63)
    low = words[word] >> shift
    # Shifting by (64 - shift) would be a shift by 64 when shift is 0, so
    # split it into a shift by 1 and a shift by (63 - shift).
    high = (words[word + 1] << np.uint64(1)) << (np.uint64(63) - shift)
    return (low | high) & np.uint64((1 << width) - 1)


def unpack(words: np.ndarray, width: int, n: int) -> np.ndarray:
    """Unpack the first ``n`` values."""
    return unpack_at(words, width, np.arange(n, dtype=np.uint64))
