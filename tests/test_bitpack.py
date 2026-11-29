import numpy as np
import pytest

from packedjit import bitpack, encoder


def slow_pack(values, width):
    """Reference packer using one big Python integer."""
    big = 0
    for i, v in enumerate(values):
        big |= int(v) << (i * width)
    nwords = bitpack.packed_words(len(values), width)
    return np.array([(big >> (64 * k)) & (2**64 - 1) for k in range(nwords)], dtype=np.uint64)


@pytest.mark.parametrize("width", range(0, 33))
def test_round_trip_every_width(width):
    rng = np.random.default_rng(width)
    for n in (0, 1, 63, 64, 65, 127, 1000):
        values = rng.integers(0, 2**width, size=n, dtype=np.uint64)
        if n:
            values[0] = 2**width - 1  # all bits set
            values[-1] = 2**width - 1
        words = bitpack.pack(values, width)
        assert words.size == bitpack.packed_words(n, width)
        assert words[-1] == 0  # padding word untouched
        np.testing.assert_array_equal(bitpack.unpack(words, width, n), values)


@pytest.mark.parametrize("width", range(1, 33))
def test_matches_bigint_reference(width):
    rng = np.random.default_rng(100 + width)
    values = rng.integers(0, 2**width, size=300, dtype=np.uint64)
    np.testing.assert_array_equal(bitpack.pack(values, width), slow_pack(values, width))


@pytest.mark.parametrize("width", [w for w in range(1, 33) if 64 % w])
def test_values_that_cross_word_boundaries(width):
    # Give every straddling value a distinct pattern with both end bits set,
    # and everything else zero, so a wrong split shows up.
    n = 640
    idx = np.arange(n)
    crossing = (idx * width) % 64 + width > 64
    assert crossing.any()
    values = np.zeros(n, dtype=np.uint64)
    values[crossing] = (1 << (width - 1)) | 1
    words = bitpack.pack(values, width)
    np.testing.assert_array_equal(bitpack.unpack(words, width, n), values)
    picked = np.flatnonzero(crossing)[::-1]
    np.testing.assert_array_equal(bitpack.unpack_at(words, width, picked), values[picked])


def test_rejects_values_too_wide():
    with pytest.raises(ValueError):
        bitpack.pack([8], 3)
    with pytest.raises(ValueError):
        bitpack.pack([1], 0)
    with pytest.raises(ValueError):
        bitpack.pack([1], 33)


def test_uniform_encoding_with_negative_base():
    values = np.array([-5, 0, 7, -5, 2], dtype=np.int64)
    words, base, width = encoder.encode_uniform(values)
    assert (base, width) == (-5, 4)
    np.testing.assert_array_equal(encoder.decode_uniform(words, base, width, 5), values)


def test_constant_column_has_width_zero():
    values = np.full(100, 42, dtype=np.int64)
    words, base, width = encoder.encode_uniform(values)
    assert (base, width) == (42, 0)
    np.testing.assert_array_equal(encoder.decode_uniform(words, base, width, 100), values)


@pytest.mark.parametrize("n", [0, 1, 64, 100, 128, 1000])
def test_chunked_round_trip(n):
    rng = np.random.default_rng(n)
    # A sorted column gives each chunk a different base and a small width.
    values = np.sort(rng.integers(-1000, 10**6, size=n, dtype=np.int64))
    if n >= 128:
        values[64:128] = 7  # a width-0 chunk in the middle
    words, meta = encoder.encode_chunked(values, 6)
    np.testing.assert_array_equal(encoder.decode_chunked(words, meta, n, 6), values)


@pytest.mark.parametrize("width_values", [1, 5, 1000, 2**31])
def test_uniform_buffer_read_through_chunk_metadata(width_values):
    rng = np.random.default_rng(3)
    values = rng.integers(10, 10 + width_values, size=1000, dtype=np.int64)
    words, base, width = encoder.encode_uniform(values)
    for shift in (6, 8):
        meta = encoder.uniform_as_chunks(1000, base, width, shift)
        np.testing.assert_array_equal(encoder.decode_chunked(words, meta, 1000, shift), values)


def test_dictionary_is_sorted():
    dictionary, codes = encoder.build_dictionary(["R", "A", "N", "A"])
    assert dictionary == ["A", "N", "R"]
    assert codes.tolist() == [2, 0, 1, 0]


def test_reduce_scale():
    values, scale = encoder.reduce_scale(np.array([100, 2400, 5000]), 2)
    assert scale == 0 and values.tolist() == [1, 24, 50]
    values, scale = encoder.reduce_scale(np.array([100, 2450]), 2)
    assert scale == 1 and values.tolist() == [10, 245]
