from __future__ import annotations

import numpy as np

MAX_WIDTH = 32


def width_for(max_value: int) -> int:
    if max_value < 0:
        raise ValueError("values must be non-negative")
    return int(max_value).bit_length()


def packed_words(n: int, width: int) -> int:
    return max((n * width + 63) // 64, 1) + 1


def _check_width(width: int) -> None:
    if not 0 <= width <= MAX_WIDTH:
        raise ValueError(f"width must be between 0 and {MAX_WIDTH}, got {width}")


def pack(values, width: int) -> np.ndarray:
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

    nblocks = (n + 63) // 64
    padded = np.zeros(nblocks * 64, dtype=np.uint64)
    padded[:n] = vals
    blocks = padded.reshape(nblocks, 64)
    packed = np.zeros((nblocks, width), dtype=np.uint64)
    for j in range(64):
        word, shift = divmod(j * width, 64)
        packed[:, word] |= blocks[:, j] << np.uint64(shift)
        if shift + width > 64:
            packed[:, word + 1] |= blocks[:, j] >> np.uint64(64 - shift)
    used = (n * width + 63) // 64
    out[:used] = packed.reshape(-1)[:used]
    return out


def unpack_at(words: np.ndarray, width: int, index) -> np.ndarray:
    _check_width(width)
    idx = np.asarray(index, dtype=np.uint64)
    if width == 0:
        return np.zeros(idx.shape, dtype=np.uint64)
    bit = idx * np.uint64(width)
    word = (bit >> np.uint64(6)).astype(np.intp)
    shift = bit & np.uint64(63)
    low = words[word] >> shift
    high = (words[word + 1] << np.uint64(1)) << (np.uint64(63) - shift)
    return (low | high) & np.uint64((1 << width) - 1)


def unpack(words: np.ndarray, width: int, n: int) -> np.ndarray:
    return unpack_at(words, width, np.arange(n, dtype=np.uint64))
