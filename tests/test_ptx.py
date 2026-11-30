"""Static checks on the PTX that clang's NVPTX back end makes from generated kernels.

Skipped without a clang that has the NVPTX target (Apple's clang has none;
Homebrew's llvm does). See tools/ptx_stats.py for what these counts mean.
"""

import sys
from pathlib import Path

import pytest

from packedjit import codegen, queries, sqlfront
from packedjit.codegen import Options

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import ptx_stats  # noqa: E402

pytestmark = pytest.mark.skipif(ptx_stats.find_clang() is None, reason="no clang with the NVPTX target")


def stats(cat, sql, opt):
    return ptx_stats.stats(ptx_stats.to_ptx(codegen.generate(sqlfront.bind(sql, cat), cat, opt).source))


@pytest.mark.parametrize("reduce", codegen.REDUCTIONS)
def test_group_totals_stay_out_of_local_memory(cat, reduce):
    # Q1 has 6 groups x 6 totals. Indexed by the run-time group number they
    # need a 288-byte local array; with the switch every index is constant.
    switch = stats(cat, queries.TPCH_Q1, Options("C", reduce=reduce))
    index = stats(cat, queries.TPCH_Q1, Options("C", reduce=reduce, acc="index"))
    assert switch["local_bytes"] == 0 and switch["ld_local"] == 0 and switch["st_local"] == 0
    assert index["local_bytes"] == 6 * 6 * 8 and index["st_local"] > 0


def test_narrow_kernels_need_fewer_64_bit_instructions_per_row(cat):
    for opt in (Options("C"), Options("C", True, True, plan="warp", merge_ranges=True, split="warp")):
        wide = stats(cat, queries.TPCH_Q6, opt)
        narrow = stats(cat, queries.TPCH_Q6, Options(**{**opt.__dict__, "narrow": True}))
        assert narrow["loop_int64_ops"] < 0.6 * wide["loop_int64_ops"], (wide, narrow)
        assert narrow["loop_instructions"] < wide["loop_instructions"]
        assert narrow["mul64"] < wide["mul64"]


def test_row_loop_is_found(cat):
    s = stats(cat, queries.TPCH_Q6, Options("C"))
    assert 0 < s["loop_instructions"] < s["instructions"]
