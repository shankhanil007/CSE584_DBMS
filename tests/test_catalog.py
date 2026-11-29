import numpy as np

from packedjit.catalog import Catalog


def test_lineitem_columns(cat):
    assert cat.n == 60175
    assert "l_comment" in cat.skipped
    assert cat.column("l_returnflag").dictionary == ["A", "N", "R"]
    assert cat.column("l_linestatus").dictionary == ["F", "O"]
    assert cat.column("l_shipdate").kind == "date"
    assert cat.column("l_extendedprice").scale == 2
    assert cat.column("l_quantity").scale == 0  # always whole, so scale was reduced
    assert cat.column("l_quantity").width == 6
    assert cat.column("l_discount").width == 4


def test_all_layouts_decode_to_the_same_values(cat):
    for name in cat.columns:
        plain = cat.decode(name, "plain")
        np.testing.assert_array_equal(cat.decode(name, "uniform"), plain)
        np.testing.assert_array_equal(cat.decode(name, "chunked"), plain)


def test_exported_values_match_duckdb(cat, duck):
    price = duck.execute("select sum(l_extendedprice * 100)::bigint from lineitem").fetchone()[0]
    assert int(cat.decode("l_extendedprice").sum()) == price
    days = duck.execute(
        "select datediff('day', date '1970-01-01', l_shipdate) from lineitem order by rowid limit 50"
    ).fetchall()
    assert cat.decode("l_shipdate")[:50].tolist() == [d[0] for d in days]
    flags = duck.execute("select l_returnflag from lineitem order by rowid limit 50").fetchall()
    col = cat.column("l_returnflag")
    assert [col.dictionary[c] for c in cat.decode("l_returnflag")[:50]] == [f[0] for f in flags]


def test_reload_from_disk(cat):
    again = Catalog.load(cat.path)
    assert again.columns == cat.columns
    assert again.chunk_shift == cat.chunk_shift
    assert again.skipped == cat.skipped


def test_packed_is_smaller_than_plain(cat):
    plain = sum(cat.nbytes(c, "plain") for c in cat.columns)
    uniform = sum(cat.nbytes(c, "uniform") for c in cat.columns)
    chunked = sum(cat.nbytes(c, "chunked") for c in cat.columns)
    assert uniform < plain and chunked < plain
    # Per-chunk encoding pays off on a sorted column and not on a random one,
    # where the chunk metadata costs more than it saves.
    assert cat.nbytes("l_orderkey", "chunked") < cat.nbytes("l_orderkey", "uniform")
    assert cat.nbytes("l_discount", "chunked") > cat.nbytes("l_discount", "uniform")


def test_zone_maps(cat):
    from packedjit.catalog import zone_map

    zone = cat.zone("l_shipdate")
    assert zone.shape == (cat.nchunks, 2)
    v = cat.decode("l_shipdate", "plain")
    rows = 1 << cat.chunk_shift
    for c in (0, 7, cat.nchunks - 1):
        part = v[c * rows:(c + 1) * rows]
        assert zone[c].tolist() == [part.min(), part.max()]
    np.testing.assert_array_equal(zone_map(v, cat.chunk_shift), zone)
    # A catalog written before zone maps existed computes them on first use.
    (cat.path / "l_tax.zone.npy").rename(cat.path / "l_tax.zone.bak")
    try:
        np.testing.assert_array_equal(Catalog.load(cat.path).zone("l_tax"), zone_map(cat.plain("l_tax"), cat.chunk_shift))
    finally:
        (cat.path / "l_tax.zone.bak").rename(cat.path / "l_tax.zone.npy")


def test_row_orders(cat, sorted_cat, tmp_path):
    import pytest

    from packedjit import data

    assert cat.order == "tpch" and sorted_cat.order == "sorted:l_shipdate"
    assert np.all(np.diff(sorted_cat.decode("l_shipdate")) >= 0)
    for name in ("l_extendedprice", "l_returnflag"):  # same rows, different order
        np.testing.assert_array_equal(np.sort(sorted_cat.decode(name)), np.sort(cat.decode(name)))
    assert Catalog.load(sorted_cat.path).order == "sorted:l_shipdate"
    for bad in ("sorted:", "shuffled:x", "random"):
        with pytest.raises(ValueError):
            data.parse_order(bad)
    assert data.parse_order("shuffled") == ("shuffled", 42)
