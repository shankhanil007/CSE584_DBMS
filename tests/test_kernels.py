"""Generated kernels, run on the CPU twin and checked against DuckDB."""

import itertools

import numpy as np
import pytest

from packedjit import catalog, codegen, engine, numpy_ref, queries, result, sqlfront, twin
from packedjit.codegen import Options


def all_configs():
    for level in codegen.LEVELS:
        for enc, late, args in itertools.product([False, True], repeat=3):
            if enc and level != "C":
                continue
            options = Options(level, enc, late, args)
            for layout in (("uniform", "chunked") if level == "A" else (None,)):
                yield pytest.param(options, layout, id=options.label + (f"/{layout}" if layout else ""))


@pytest.mark.parametrize("name", sorted(queries.TPCH))
def test_numpy_reference_matches_duckdb(cat, duck, name):
    sql = queries.TPCH[name]
    expected = duck.execute(sql).fetchall()
    for layout in catalog.LAYOUTS:
        bound, rows = engine.run_query(sql, cat, "numpy", layout=layout)
        assert result.rows_match(bound, rows, expected)


@pytest.mark.parametrize("options, layout", list(all_configs()))
@pytest.mark.parametrize("name", sorted(queries.TPCH))
def test_twin_matches_duckdb(cat, duck, name, options, layout):
    sql = queries.TPCH[name]
    bound, rows = engine.run_query(sql, cat, "twin", options, layout)
    assert result.rows_match(bound, rows, duck.execute(sql).fetchall())


def test_q6_value(cat):
    # Guards against every backend and the comparison being wrong together.
    _, rows = engine.run_query(queries.TPCH_Q6, cat, "twin")
    assert str(rows[0][0]) == "1193053.2253"


LAUNCHES = {"thread": [(1, 1), (2, 64), (7, 13)], "warp": [(1, 32), (2, 64), (5, 160)],
            "block": [(1, 32), (3, 96), (2, 256)]}
MINMAX_SQL = ("select l_shipmode, min(l_shipdate), max(l_extendedprice), sum(l_quantity), count(*) "
              "from lineitem where l_tax < 0.05 group by l_shipmode")


@pytest.mark.parametrize("reduce", codegen.REDUCTIONS)
@pytest.mark.parametrize("sql", [queries.TPCH_Q1, queries.TPCH_Q6, MINMAX_SQL], ids=["q1", "q6", "minmax"])
def test_thread_count_does_not_change_the_answer(cat, sql, reduce):
    # The warp and block reductions run with one OS thread per CUDA thread
    # and real barriers, so the shuffles and shared memory run as written.
    bound = sqlfront.bind(sql, cat)
    kernel = codegen.generate(bound, cat, Options("C", True, True, reduce=reduce))
    expected = numpy_ref.execute(bound, cat)
    for grid, block in LAUNCHES[reduce]:
        np.testing.assert_array_equal(twin.run(kernel, bound, cat, grid=grid, block=block), expected)


def test_reduction_code(cat):
    bound = sqlfront.bind(queries.TPCH_Q6, cat)
    src = {r: codegen.generate(bound, cat, Options("C", reduce=r)).source for r in codegen.REDUCTIONS}
    assert "__shfl_down_sync" not in src["thread"] and "__syncthreads" not in src["thread"]
    assert "__shfl_down_sync" in src["warp"] and "__syncthreads" not in src["warp"]
    assert "__shfl_down_sync" in src["block"] and "__syncthreads" in src["block"]
    assert Options().reduce == "block" and "red:" not in Options().label
    assert Options(reduce="thread").label == "C+red:thread"
    with pytest.raises(ValueError):
        Options(reduce="grid")
    kernel = codegen.generate(bound, cat, Options("C"))
    with pytest.raises(ValueError):
        twin.run(kernel, bound, cat, block=48)  # not a multiple of 32


def test_block_reduction_falls_back_to_warp_when_shared_memory_is_short(cat):
    # 4 groups x 6 slots x 32 warps x 8 bytes fits in 48 KiB; 64 x 6 x 32 x 8 does not.
    sql = ("select l_linenumber, l_returnflag, l_linestatus, count(*), sum(l_quantity), "
           "min(l_tax), max(l_tax), sum(l_discount) from lineitem "
           "group by l_linenumber, l_returnflag, l_linestatus")
    bound = sqlfront.bind(sql, cat)
    assert 32 * bound.ngroups * bound.nslots * 8 > codegen.SHARED_LIMIT
    kernel = codegen.generate(bound, cat, Options("C", local_limit=10_000))
    assert "__shfl_down_sync" in kernel.source and "__syncthreads" not in kernel.source
    np.testing.assert_array_equal(twin.run(kernel, bound, cat), numpy_ref.execute(bound, cat))


@pytest.mark.parametrize("level", codegen.LEVELS)
def test_per_row_atomics_path(cat, duck, level):
    sql = ("select l_shipmode, min(l_shipdate), max(l_extendedprice), sum(l_quantity), count(*) "
           "from lineitem where l_tax < 0.05 group by l_shipmode")
    expected = duck.execute(sql).fetchall()
    for limit in (0, 64):  # shared-result atomics, then per-thread accumulators
        bound, rows = engine.run_query(sql, cat, "twin", Options(level, local_limit=limit))
        assert result.rows_match(bound, rows, expected)
    assert "atomicMin" in codegen.generate(bound, cat, Options(level, local_limit=0)).source


def test_empty_result(cat, duck):
    for sql in ("select sum(l_tax), min(l_shipdate), avg(l_tax), count(*) from lineitem where l_quantity > 1000",
                "select l_returnflag, count(*) from lineitem where l_returnflag = 'X' group by l_returnflag"):
        bound, rows = engine.run_query(sql, cat, "twin", Options("C", True, True))
        assert result.rows_match(bound, rows, duck.execute(sql).fetchall())
    assert rows == []


def test_level_a_source_holds_no_encoding(cat):
    bound = sqlfront.bind(queries.TPCH_Q6, cat)
    a = codegen.generate(bound, cat, Options("A")).source
    c = codegen.generate(bound, cat, Options("C")).source
    base = str(cat.column("l_extendedprice").base)
    assert "unpack_generic" in a and base not in a
    assert "unpack_generic" not in c and base in c
    assert "width 24" in c


def test_level_c_skips_the_second_word_when_width_divides_64(cat):
    assert cat.column("l_discount").width == 4
    src = codegen.generate(sqlfront.bind(queries.TPCH_Q6, cat), cat, Options("C")).source
    reader = src.split("get_l_discount(")[1].split("}")[0]
    assert "word + 1" not in reader


def test_encoded_predicates_compare_packed_values(cat):
    bound = sqlfront.bind(queries.TPCH_Q6, cat)
    src = codegen.generate(bound, cat, Options("C", encoded_predicates=True)).source
    shifted = 8766 - cat.column("l_shipdate").base
    assert f"(r_l_shipdate >= {shifted}LL)" in src
    assert "v_l_shipdate" not in src  # the date is never turned back into a value


def test_late_unpack_reads_other_columns_after_the_filter(cat):
    bound = sqlfront.bind(queries.TPCH_Q6, cat)
    for options in (Options("C", late_unpack=True), Options("A", late_unpack=True), Options("P", late_unpack=True)):
        lines = codegen.generate(bound, cat, options).source.splitlines()
        test = next(i for i, line in enumerate(lines) if "continue;" in line)
        read = next(i for i, line in enumerate(lines) if "v_l_extendedprice =" in line)
        assert read > test
    lines = codegen.generate(bound, cat, Options("C")).source.splitlines()
    test = next(i for i, line in enumerate(lines) if "continue;" in line)
    assert next(i for i, line in enumerate(lines) if "v_l_extendedprice =" in line) < test


def test_const_args_share_one_kernel_across_constants(cat, duck):
    template = "select sum(l_extendedprice) from lineitem where l_quantity < {} and l_shipdate >= date '{}'"
    kernels = []
    for qty, day in [(10, "1994-01-01"), (30, "1996-06-15")]:
        sql = template.format(qty, day)
        bound = sqlfront.bind(sql, cat)
        kernel = codegen.generate(bound, cat, Options("C", encoded_predicates=True, const_args=True))
        rows = result.finalize(bound, twin.run(kernel, bound, cat), cat)
        assert result.rows_match(bound, rows, duck.execute(sql).fetchall())
        # Compare the code only: the first line is a comment holding the SQL.
        kernels.append(kernel.source.split("\n", 1)[1])
    assert kernels[0] == kernels[1]


def test_invalid_options():
    with pytest.raises(ValueError):
        Options("A", encoded_predicates=True)
    with pytest.raises(ValueError):
        Options("B")
    with pytest.raises(ValueError):
        codegen.layout_for(Options("C"), "chunked")


def test_synthetic_columns_with_awkward_encodings(tmp_path):
    # Width 0, width 32, a negative base, a width that straddles words, and a
    # row count that is not a multiple of 64 or of the chunk size.
    n = 1003
    rng = np.random.default_rng(5)
    raw = {
        "k": ("int", 0, np.full(n, 7), None),
        "wide": ("int", 0, rng.integers(-2**31, 2**31, n), None),
        "neg": ("int", 0, rng.integers(-500, -400, n), None),
        "odd": ("int", 0, rng.integers(0, 2**13, n), None),
        "g": ("int", 0, rng.integers(-2, 3, n), None),
    }
    cat = catalog.build(tmp_path, "t", raw, chunk_shift=6)
    assert [cat.column(c).width for c in ("k", "wide")] == [0, 32]
    sql = ("select g, sum(k * neg), min(wide), max(wide), sum(odd), count(*) from t "
           "where wide > -1000000000 and neg <> -450 and k = 7 and odd between 100 and 8000 group by g")
    bound = sqlfront.bind(sql, cat)
    expected = numpy_ref.execute(bound, cat, "plain")
    assert expected[:, 0].sum() > 100
    for param in all_configs():
        options, layout = param.values
        kernel = codegen.generate(bound, cat, options)
        np.testing.assert_array_equal(twin.run(kernel, bound, cat, layout), expected, err_msg=param.id)
