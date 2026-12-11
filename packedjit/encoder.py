from __future__ import annotations

import numpy as np

from . import bitpack

META_FIELDS = 3
MIN_CHUNK_SHIFT = 6


def choose_base_width(values: np.ndarray) -> tuple[int, int]:
    if values.size == 0:
        return 0, 0
    lo, hi = int(values.min()), int(values.max())
    width = bitpack.width_for(hi - lo)
    if width > bitpack.MAX_WIDTH:
        raise ValueError(
            f"value range {lo}..{hi} needs {width} bits, more than the "
            f"{bitpack.MAX_WIDTH} supported"
        )
    return lo, width


def _deltas(values: np.ndarray, base: int) -> np.ndarray:
    return (values.astype(np.int64) - np.int64(base)).astype(np.uint64)


def encode_uniform(values: np.ndarray) -> tuple[np.ndarray, int, int]:
    base, width = choose_base_width(values)
    return bitpack.pack(_deltas(values, base), width), base, width


def decode_uniform(words: np.ndarray, base: int, width: int, n: int) -> np.ndarray:
    return bitpack.unpack(words, width, n).astype(np.int64) + np.int64(base)


def _check_chunk_shift(chunk_shift: int) -> None:
    if chunk_shift < MIN_CHUNK_SHIFT:
        raise ValueError(f"chunk_shift must be at least {MIN_CHUNK_SHIFT}")


def encode_chunked(values: np.ndarray, chunk_shift: int) -> tuple[np.ndarray, np.ndarray]:
    _check_chunk_shift(chunk_shift)
    rows = 1 << chunk_shift
    n = values.size
    nchunks = max((n + rows - 1) // rows, 1)
    meta = np.zeros((nchunks, META_FIELDS), dtype=np.int64)
    parts = []
    offset = 0
    for c in range(nchunks):
        chunk = values[c * rows : (c + 1) * rows]
        base, width = choose_base_width(chunk)
        words = bitpack.pack(_deltas(chunk, base), width)[:-1]
        if width == 0:
            words = words[:0]
        meta[c] = (offset, base, width)
        parts.append(words)
        offset += words.size
    parts.append(np.zeros(2, dtype=np.uint64))
    return np.concatenate(parts), meta


def uniform_as_chunks(n: int, base: int, width: int, chunk_shift: int) -> np.ndarray:
    _check_chunk_shift(chunk_shift)
    rows = 1 << chunk_shift
    nchunks = max((n + rows - 1) // rows, 1)
    meta = np.empty((nchunks, META_FIELDS), dtype=np.int64)
    meta[:, 0] = np.arange(nchunks, dtype=np.int64) * (rows * width // 64)
    meta[:, 1] = base
    meta[:, 2] = width
    return meta


def decode_chunked(words: np.ndarray, meta: np.ndarray, n: int, chunk_shift: int) -> np.ndarray:
    out = np.empty(n, dtype=np.int64)
    rows = 1 << chunk_shift
    for c in range(meta.shape[0]):
        start = c * rows
        count = min(rows, n - start)
        if count <= 0:
            break
        offset, base, width = (int(x) for x in meta[c])
        out[start : start + count] = (
            bitpack.unpack(words[offset:], width, count).astype(np.int64) + base
        )
    return out


def build_dictionary(strings) -> tuple[list[str], np.ndarray]:
    dictionary, codes = np.unique(np.asarray(strings, dtype=object), return_inverse=True)
    return [str(s) for s in dictionary], codes.astype(np.int64)


def reduce_scale(values: np.ndarray, scale: int) -> tuple[np.ndarray, int]:
    while scale > 0 and values.size and not np.any(values % 10):
        values = values // 10
        scale -= 1
    return values, scale
