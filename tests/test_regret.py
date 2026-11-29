"""Tests for planner regret."""

import csv
import math

import pytest

from packedjit import cli, planner, queries, regret, sqlfront

Q6 = queries.TPCH_Q6


def test_all_orders_tries_every_permutation(cat):
    bound = sqlfront.bind(Q6, cat)
    perms = regret.all_orders(bound, cat)
    assert len(perms) == math.factorial(3)  # ship date, discount, quantity
    assert len({p["stage_order"] for p in perms}) == len(perms)
    # Order should not change which rows pass.
    assert len({p["passed"] for p in perms}) == 1


@pytest.mark.parametrize("zone", [False, True])
def test_regret_is_never_negative_and_some_order_is_best(cat, sorted_cat, zone):
    for c in (cat, sorted_cat):
        rows = regret.regret(sqlfront.bind(Q6, c), c, zone_skip=zone, name="q6")
        assert [r["order"] for r in rows] == list(planner.ORDERS)
        for r in rows:
            assert r["thread_regret"] >= -1e-9 and r["warp_regret"] >= -1e-9
            assert r["thread_bits"] == pytest.approx(r["best_thread_bits"] + r["thread_regret"])


def test_rank_is_close_to_best_per_thread(cat):
    rows = {r["order"]: r for r in regret.regret(sqlfront.bind(Q6, cat), cat, name="q6")}
    # rank should be the best (or very close) per thread because TPC-H
    # columns are almost independent.
    assert rows["rank"]["thread_regret"] <= 0.02 * rows["rank"]["best_thread_bits"]
    # selectivity does not look at bit widths, so it is worse on Q6.
    assert rows["selectivity"]["thread_regret"] > rows["rank"]["thread_regret"]


def test_drifted_stats_widen_min_max_and_keep_answers_correct(cat):
    bound = sqlfront.bind(Q6, cat)
    stats = regret.drifted_stats(cat, bound.filter_columns, 0.5, seed=1)
    for name in bound.filter_columns:
        real, seen = cat.column(name), stats.column(name)
        assert seen.min <= real.min and seen.max >= real.max
    # Everything else should be the same as the real catalog.
    assert stats.n == cat.n and stats.nchunks == cat.nchunks
    # regret() fails if a plan from old statistics changes the answer.
    rows = regret.regret(bound, cat, stats, zone_skip=True, name="q6")
    assert len(rows) == len(planner.ORDERS)


def test_drift_must_not_be_negative(cat):
    with pytest.raises(ValueError):
        regret.drifted_stats(cat, ["l_quantity"], -0.1)


def test_stale_zone_maps_from_other_row_order_stay_correct(cat, sorted_cat):
    # Plan with zone maps from sorted data but run on TPC-H order. Answers
    # must still be the same.
    rows = regret.regret(sqlfront.bind(Q6, cat), cat, sorted_cat, zone_skip=True, name="q6")
    assert all(r["warp_regret"] >= -1e-9 for r in rows)


def test_summary_counts_queries_and_best(cat):
    records = []
    for sql in (Q6, "select sum(l_tax) from lineitem where l_quantity < 10 and l_discount > 0.08"):
        records += regret.regret(sqlfront.bind(sql, cat), cat)
    summary = {s["order"]: s for s in regret.summarize(records)}
    assert set(summary) == set(planner.ORDERS)
    for s in summary.values():
        assert s["queries"] == 2
        assert 0 <= s["thread_best"] <= 2 and 0 <= s["warp_best"] <= 2
        assert s["thread_regret_max"] >= s["thread_regret_mean"] >= 0
    assert "regret" in regret.format_summary(list(summary.values()))


def test_cli_regret_writes_csv(cat, sorted_cat, tmp_path, capsys):
    out = tmp_path / "regret.csv"
    code = cli.main(["regret", "--data", str(cat.path), "--stats", str(sorted_cat.path),
                     "--drift", "0.25", "--zone", "--out", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "planner statistics:" in text and "warp" in text
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert [r["order"] for r in rows] == list(planner.ORDERS)
    assert all(float(r["thread_regret"]) >= -1e-9 for r in rows)


# -- skewed data -----------------------------------------------------------------

SKEW_COLS = ["l_shipdate", "l_discount", "l_quantity"]


@pytest.fixture(scope="module")
def skewed_cat(cat, tmp_path_factory):
    return regret.skewed_catalog(cat, tmp_path_factory.mktemp("skewed"), SKEW_COLS, 3.0)


def test_skew_keeps_min_max_but_moves_values_down(cat, skewed_cat):
    import numpy as np

    assert skewed_cat.n == cat.n and "skewed" in skewed_cat.order
    for name in SKEW_COLS:
        real, sk = cat.column(name), skewed_cat.column(name)
        assert (sk.min, sk.max, sk.width) == (real.min, real.max, real.width)
        assert np.median(skewed_cat.plain(name)) < np.median(cat.plain(name))
    # Other columns should not change.
    assert (skewed_cat.plain("l_tax") == cat.plain("l_tax")).all()


def test_skew_makes_min_max_estimates_wrong(cat, skewed_cat):
    fresh = regret.regret(sqlfront.bind(Q6, cat), cat, name="q6")
    skewed = regret.regret(sqlfront.bind(Q6, skewed_cat), skewed_cat, name="q6")
    assert max(r["sel_error_max"] for r in fresh) < 0.02
    assert min(r["sel_error_max"] for r in skewed) > 0.10
    for r in skewed:
        assert r["thread_regret"] >= -1e-9 and r["warp_regret"] >= -1e-9


def test_skew_rejects_bad_input(cat, tmp_path):
    with pytest.raises(ValueError):
        regret.skewed_catalog(cat, tmp_path / "a", ["l_quantity"], 0)
    with pytest.raises(ValueError):
        regret.skewed_catalog(cat, tmp_path / "b", ["l_shipmode"], 3.0)  # a dictionary column


def test_cli_skew_then_regret(cat, tmp_path, capsys):
    out = tmp_path / "skewed"
    assert cli.main(["skew", "--data", str(cat.path), "--out", str(out), "--theta", "2"]) == 0
    assert cli.main(["regret", "--data", str(out), "--variants"]) == 0
    text = capsys.readouterr().out
    assert "skewed theta=2" in text and "pass-rate estimates" in text
