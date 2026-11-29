import datetime

import pytest

from packedjit import queries, sqlfront
from packedjit.sqlfront import Arith, BoolConst, Cmp, Col, Const, Logic, UnsupportedSQL, bind


def where(cat, condition):
    return bind(f"select count(*) from lineitem where {condition}", cat).where


def test_q6_constants_are_folded(cat):
    b = bind(queries.TPCH_Q6, cat)
    assert b.where == Logic("and", (
        Cmp(">=", Col("l_shipdate"), Const(8766)),  # 1994-01-01
        Cmp("<", Col("l_shipdate"), Const(9131)),  # 1995-01-01
        Cmp(">=", Col("l_discount", 2), Const(5, 2)),
        Cmp("<=", Col("l_discount", 2), Const(7, 2)),
        Cmp("<", Col("l_quantity"), Const(24)),
    ))
    assert b.slots[1].expr == Arith("*", Col("l_extendedprice", 2), Col("l_discount", 2), 4)
    assert b.filter_columns == ["l_shipdate", "l_discount", "l_quantity"]
    assert b.columns == ["l_shipdate", "l_discount", "l_quantity", "l_extendedprice"]


def test_q1_shape(cat):
    b = bind(queries.TPCH_Q1, cat)
    cutoff = sqlfront.date_to_days(datetime.date(1998, 9, 2))
    assert b.where == Cmp("<=", Col("l_shipdate"), Const(cutoff))
    assert [(g.col, g.card) for g in b.groups] == [("l_returnflag", 3), ("l_linestatus", 2)]
    # count, sum_qty, sum_base_price, sum_disc_price, sum_charge, sum of discount:
    # the three averages reuse sums where they can.
    assert b.nslots == 6
    assert b.slots[4].expr.scale == 6
    assert b.order_by == ((0, False), (1, False))


def test_one_minus_discount_is_scaled(cat):
    b = bind("select sum(l_extendedprice * (1 - l_discount)) from lineitem", cat)
    inner = b.slots[1].expr.right
    assert inner == Arith("-", Const(100, 2), Col("l_discount", 2), 2)


@pytest.mark.parametrize("text, expected", [
    ("date '1994-01-31' + interval '1' month", datetime.date(1994, 2, 28)),
    ("date '1996-02-29' + interval '1' year", datetime.date(1997, 2, 28)),
    ("date '1998-12-01' - interval '90' day", datetime.date(1998, 9, 2)),
    ("date '1994-11-15' + interval '3' month", datetime.date(1995, 2, 15)),
])
def test_date_arithmetic(cat, duck, text, expected):
    assert where(cat, f"l_shipdate < {text}") == Cmp("<", Col("l_shipdate"), Const(sqlfront.date_to_days(expected)))
    assert duck.execute(f"select cast({text} as date)").fetchone()[0] == expected


def test_constant_scale_is_reduced_to_keep_the_column_bare(cat):
    assert where(cat, "l_quantity < 24.00") == Cmp("<", Col("l_quantity"), Const(24))
    # 24.5 cannot be written at scale 0, so the column is scaled up instead.
    assert where(cat, "l_quantity < 24.5") == Cmp(
        "<", Arith("*", Col("l_quantity"), Const(10, 1), 1), Const(245, 1))


def test_constant_on_the_left_is_flipped(cat):
    assert where(cat, "24 > l_quantity") == Cmp("<", Col("l_quantity"), Const(24))


def test_strings_become_dictionary_codes(cat):
    flag = Col("l_returnflag")  # dictionary: A, N, R
    assert where(cat, "l_returnflag = 'N'") == Cmp("==", flag, Const(1))
    assert where(cat, "l_returnflag = 'X'") == BoolConst(False)
    assert where(cat, "l_returnflag <> 'X'") is None  # always true
    assert where(cat, "l_returnflag < 'N'") == Cmp("<", flag, Const(1))
    assert where(cat, "l_returnflag <= 'N'") == Cmp("<", flag, Const(2))
    assert where(cat, "l_returnflag > 'B'") == Cmp(">=", flag, Const(1))
    assert where(cat, "'N' <= l_returnflag") == Cmp(">=", flag, Const(1))
    assert where(cat, "l_returnflag in ('A', 'X', 'R')") == Logic(
        "or", (Cmp("==", flag, Const(0)), Cmp("==", flag, Const(2))))


def test_string_compared_with_date_column(cat):
    assert where(cat, "l_shipdate >= '1994-01-01'") == Cmp(">=", Col("l_shipdate"), Const(8766))


@pytest.mark.parametrize("sql", [
    "select count(*) from lineitem, orders",
    "select count(*) from orders",
    "select count(*) from lineitem where l_nosuchcolumn = 1",
    "select count(*) from lineitem where l_comment = 'x'",
    "select count(*) from lineitem where l_returnflag = l_linestatus",
    "select l_tax, count(*) from lineitem",
    "select sum(l_tax) / count(*) from lineitem",
    "select count(distinct l_tax) from lineitem",
    "select l_orderkey, l_partkey, count(*) from lineitem group by l_orderkey, l_partkey",
    "select count(*) from lineitem order by l_tax",
    "select count(*) from lineitem limit 1",
    "delete from lineitem",
])
def test_rejects_queries_outside_the_subset(cat, sql):
    with pytest.raises(UnsupportedSQL):
        bind(sql, cat)


def test_sums_that_could_overflow_64_bits_are_refused(tmp_path):
    import numpy as np
    import pytest

    from packedjit import catalog, sqlfront

    n = 1000
    raw = {"big": ("int", 0, np.full(n, 2**31 - 1), None), "small": ("int", 0, np.arange(n), None)}
    cat = catalog.build(tmp_path, "t", raw, chunk_shift=6)
    sqlfront.bind("select sum(big * small) from t", cat)  # 2^31 * 1000 * 1000 rows fits
    with pytest.raises(sqlfront.OverflowRisk):
        sqlfront.bind("select sum(big * big * small) from t", cat)  # 2^62 * 1000 per row, times 1000 rows
    with pytest.raises(sqlfront.OverflowRisk):
        sqlfront.bind("select count(*) from t where big * big * big > 0", cat)  # one product overflows
    assert issubclass(sqlfront.OverflowRisk, sqlfront.UnsupportedSQL)
