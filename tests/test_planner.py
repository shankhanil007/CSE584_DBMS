"""The encoding-aware planner: plans, staged kernels, unpack counts."""

import numpy as np
import pytest

from packedjit import codegen, engine, planner, queries, result, sqlfront, twin
from packedjit.codegen import Options

Q6 = queries.TPCH_Q6
ALL_RULES = dict(late_unpack=True, plan="warp", merge_ranges=True, zone_skip=True)


def plan_for(sql, cat, order="warp", **kw):
    return planner.make_plan(sqlfront.bind(sql, cat), cat, order, **kw)


# -- plans ---------------------------------------------------------------------


def test_q6_stages_merge_bounds_and_drop_what_the_catalog_proves(cat):
    plan = plan_for(Q6, cat, "selectivity")
    by_col = {s.col: s for s in plan.stages}
    assert set(by_col) == {"l_shipdate", "l_discount", "l_quantity"}
    # Two bounds on ship date become one stage: [1994-01-01, 1995-01-01).
    assert (by_col["l_shipdate"].lo, by_col["l_shipdate"].hi) == (8766, 9130)
    assert (by_col["l_discount"].lo, by_col["l_discount"].hi) == (5, 7)
    # quantity < 24 has no lower bound to test.
    assert (by_col["l_quantity"].lo, by_col["l_quantity"].hi) == (None, 23)
    assert plan.residual is None and not plan.never


def test_selectivity_estimates_from_min_max_are_close(cat):
    plan = plan_for(Q6, cat)
    for s in plan.stages:
        v = cat.decode(s.col, "plain")
        actual = np.mean((v >= (s.lo if s.lo is not None else v.min())) & (v <= (s.hi if s.hi is not None else v.max())))
        assert abs(s.est_sel - actual) < 0.02, s.col


def test_orders(cat):
    names = lambda p: [s.col for s in p.stages]  # noqa: E731
    assert names(plan_for(Q6, cat, "sql")) == ["l_shipdate", "l_discount", "l_quantity"]
    assert names(plan_for(Q6, cat, "selectivity")) == ["l_shipdate", "l_discount", "l_quantity"]
    # Cheapest per thread: discount (4 bits) before quantity (6) before ship date (12).
    assert names(plan_for(Q6, cat, "rank")) == ["l_discount", "l_quantity", "l_shipdate"]
    with pytest.raises(ValueError):
        plan_for(Q6, cat, "random")


def test_warp_order_minimises_the_warp_model(cat, sorted_cat):
    for c in (cat, sorted_cat):
        best = plan_for(Q6, c, "warp")
        for order in planner.ORDERS:
            assert best.est_warp_bits <= plan_for(Q6, c, order).est_warp_bits + 1e-9


def test_rank_order_minimises_bits_per_thread(cat):
    bound = sqlfront.bind(Q6, cat)
    rank = planner.simulate(bound, cat, plan_for(Q6, cat, "rank"), True)
    for order in planner.ORDERS:
        other = planner.simulate(bound, cat, plan_for(Q6, cat, order), True)
        assert rank.thread_bits_per_row <= other.thread_bits_per_row + 1e-9


def test_residual_keeps_what_is_not_a_range(cat):
    sql = ("select count(*) from lineitem where l_quantity < 30 and "
           "(l_tax < 0.02 or l_discount > 0.08) and l_shipmode in ('AIR', 'RAIL') and l_quantity <> 7")
    plan = plan_for(sql, cat)
    assert [s.col for s in plan.stages] == ["l_quantity"]
    assert plan.residual is not None
    assert set(sqlfront.columns_of(plan.residual)) == {"l_tax", "l_discount", "l_shipmode", "l_quantity"}


def test_catalog_proves_filters_true_or_false(cat, duck):
    always = plan_for("select count(*) from lineitem where l_quantity < 1000 and l_tax >= 0", cat)
    assert always.stages == () and set(always.always_true) == {"l_quantity", "l_tax"}
    never = plan_for("select count(*) from lineitem where l_quantity > 1000", cat)
    assert never.never
    for sql in ("select count(*), sum(l_tax) from lineitem where l_quantity < 1000",
                "select count(*), sum(l_tax) from lineitem where l_quantity > 1000"):
        for opt in (Options("C", True, True, plan="warp"), Options("A", plan="rank", zone_skip=True)):
            bound, rows = engine.run_query(sql, cat, "twin", opt)
            assert result.rows_match(bound, rows, duck.execute(sql).fetchall())


# -- generated code ------------------------------------------------------------


def test_staged_kernel_tests_one_column_at_a_time(cat):
    bound = sqlfront.bind(Q6, cat)
    src = codegen.generate(bound, cat, Options("C", True, True, plan="selectivity")).source
    body = src.split("for (long long i")[1].splitlines()
    reads = [i for i, line in enumerate(body) if "= get_l_" in line]
    tests = [i for i, line in enumerate(body) if "continue;" in line]
    # read, test, read, test, read, test, then the payload read.
    assert reads[0] < tests[0] < reads[1] < tests[1] < reads[2] < tests[2] < reads[3]
    assert "get_l_extendedprice" in body[reads[3]]


def test_merged_range_is_one_unsigned_test_on_packed_codes(cat):
    bound = sqlfront.bind(Q6, cat)
    src = codegen.generate(bound, cat, Options("C", True, True, plan="warp", merge_ranges=True)).source
    lo = 8766 - cat.column("l_shipdate").base
    assert f"((unsigned long long)(r_l_shipdate - {lo}LL) > 364ull)" in src
    assert "(unsigned long long)(r_l_discount - 5LL) > 2ull" in src


def test_zone_check_only_where_it_can_skip(cat, sorted_cat):
    bound = sqlfront.bind(Q6, cat)
    k = codegen.generate(bound, cat, Options("C", **ALL_RULES))
    assert "z_l_" not in k.source  # TPC-H order: no chunk can be ruled out
    k = codegen.generate(sqlfront.bind(Q6, sorted_cat), sorted_cat, Options("C", **ALL_RULES))
    assert k.plan.zone_columns == ("l_shipdate",)
    assert "z_l_shipdate[2 * zc + 1] < 8766LL" in k.source


def test_const_args_kernel_depends_only_on_query_shape(cat, duck):
    template = ("select sum(l_extendedprice) from lineitem where l_quantity between {} and {} "
                "and l_shipdate >= date '{}'")
    opt = Options("C", True, True, True, plan="sql", merge_ranges=True, zone_skip=True)
    sources = []
    for lo, hi, day in [(10, 20, "1994-01-01"), (1, 50, "1992-01-01"), (30, 20, "1996-06-15")]:
        sql = template.format(lo, hi, day)
        bound = sqlfront.bind(sql, cat)
        kernel = codegen.generate(bound, cat, opt)
        rows = result.finalize(bound, twin.run(kernel, bound, cat), cat)
        assert result.rows_match(bound, rows, duck.execute(sql).fetchall()), sql
        sources.append(kernel.source.split("// level")[1].split("// order")[0] + kernel.source.split("extern")[1])
    assert sources[0] == sources[1] == sources[2]


@pytest.mark.parametrize("level", codegen.LEVELS)
@pytest.mark.parametrize("order", planner.ORDERS)
def test_planned_kernels_match_duckdb(cat, duck, level, order):
    enc = level == "C"
    for sql in (Q6, queries.TPCH_Q1,
                "select l_returnflag, count(*), sum(l_tax) from lineitem where l_quantity between 10 and 40 "
                "and (l_shipmode = 'AIR' or l_discount > 0.05) group by l_returnflag"):
        for opt in (Options(level, enc, True, plan=order, merge_ranges=True, zone_skip=True),
                    Options(level, False, False, True, plan=order, merge_ranges=True, local_limit=0)):
            bound, rows = engine.run_query(sql, cat, "twin", opt, "chunked" if level == "A" else None)
            assert result.rows_match(bound, rows, duck.execute(sql).fetchall()), (sql, opt.label)


# -- unpack counts ---------------------------------------------------------------


COUNT_CONFIGS = [
    Options("C"),
    Options("C", late_unpack=True),
    Options("P", late_unpack=True, plan="sql"),
    Options("C", True, False, plan="rank", merge_ranges=True),
    Options("C", True, True, plan="warp", merge_ranges=True, zone_skip=True),
    Options("A", late_unpack=True, plan="selectivity", zone_skip=True),
]


@pytest.mark.parametrize("opt", COUNT_CONFIGS, ids=lambda o: o.label)
def test_kernel_counters_equal_the_simulation(cat, sorted_cat, opt):
    opt = Options(**{**opt.__dict__, "count_unpacks": True})
    for c in (cat, sorted_cat):
        for sql in (Q6, queries.TPCH_Q1,
                    "select sum(l_tax) from lineitem where l_quantity < 20 and (l_tax < 0.03 or l_discount = 0.1)"):
            bound = sqlfront.bind(sql, c)
            kernel = codegen.generate(bound, c, opt)
            counts = np.zeros(len(kernel.columns), dtype=np.uint64)
            twin.run(kernel, bound, c, counters=counts)
            work = planner.simulate(bound, c, kernel.plan, opt.late_unpack, opt.zone_skip, opt.level)
            assert dict(zip(kernel.columns, counts.tolist())) == work.reads, (c.order, sql)


def test_simulation_matches_the_midterm_prototype_method(sorted_cat):
    # The prototype counted, per stage, the rows still alive (per thread) and
    # the 32-row groups with any row alive (per warp). Recount it here
    # independently and compare with planner.simulate.
    c = sorted_cat
    bound = sqlfront.bind(Q6, c)
    plan = plan_for(Q6, c, "selectivity")
    work = planner.simulate(bound, c, plan, late_unpack=True)
    v = {k: c.decode(k, "plain") for k in ("l_shipdate", "l_discount", "l_quantity")}
    p1 = (v["l_shipdate"] >= 8766) & (v["l_shipdate"] <= 9130)
    p2 = p1 & (v["l_discount"] >= 5) & (v["l_discount"] <= 7)
    p3 = p2 & (v["l_quantity"] < 24)
    reach = [np.ones(c.n, dtype=bool), p1, p2, p3]
    pad = (-c.n) % 32
    warp = [np.pad(r, (0, pad)).reshape(-1, 32).any(axis=1).mean() for r in reach]
    assert work.values_per_row == pytest.approx(sum(r.mean() for r in reach))
    assert work.warp_values_per_row == pytest.approx(sum(warp))
    widths = [12, 4, 6, 24]
    assert [c.column(k).width for k in ("l_shipdate", "l_discount", "l_quantity", "l_extendedprice")] == widths
    assert work.warp_bits_per_row == pytest.approx(sum(f * w for f, w in zip(warp, widths)))


def test_sorted_data_keeps_the_warp_saving_and_skips_chunks(cat, sorted_cat):
    opt = Options("C", True, **ALL_RULES)
    tpch = planner.simulate(sqlfront.bind(Q6, cat), cat, codegen.generate(
        sqlfront.bind(Q6, cat), cat, opt).plan, True, True)
    srt_kernel = codegen.generate(sqlfront.bind(Q6, sorted_cat), sorted_cat, opt)
    srt = planner.simulate(sqlfront.bind(Q6, sorted_cat), sorted_cat, srt_kernel.plan, True, True)
    assert srt.chunks_skipped > 0.6 * srt.nchunks
    assert srt.warp_bits_per_row < 0.5 * tpch.warp_bits_per_row
    assert srt.passed == tpch.passed
