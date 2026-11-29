"""Planner regret: every filter order tried, compared with the planner's choice."""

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
    # The order never changes which rows pass.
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
    # Hellerstein's rank is optimal for independent filters; TPC-H columns
    # are nearly independent, so it should be at or very near the best.
    assert rows["rank"]["thread_regret"] <= 0.02 * rows["rank"]["best_thread_bits"]
    # Selectivity alone ignores bit widths and is measurably worse on Q6.
    assert rows["selectivity"]["thread_regret"] > rows["rank"]["thread_regret"]


def test_drifted_stats_widen_min_max_and_keep_answers_correct(cat):
    bound = sqlfront.bind(Q6, cat)
    stats = regret.drifted_stats(cat, bound.filter_columns, 0.5, seed=1)
    for name in bound.filter_columns:
        real, seen = cat.column(name), stats.column(name)
        assert seen.min <= real.min and seen.max >= real.max
    # Other catalog facts are forwarded unchanged.
    assert stats.n == cat.n and stats.nchunks == cat.nchunks
    # regret() raises if a plan from stale statistics changes the answer.
    rows = regret.regret(bound, cat, stats, zone_skip=True, name="q6")
    assert len(rows) == len(planner.ORDERS)


def test_drift_must_not_be_negative(cat):
    with pytest.raises(ValueError):
        regret.drifted_stats(cat, ["l_quantity"], -0.1)


def test_stale_zone_maps_from_other_row_order_stay_correct(cat, sorted_cat):
    # Plan with the sorted copy's zone maps, measure on TPC-H order: skipping
    # must use the real zone maps, so every order still gets the same answer.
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
