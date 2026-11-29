"""packedjit/gpu.py run against a CuPy stand-in (tests/fake_cupy.py).

This checks the runtime's own logic on a machine without a GPU: argument
order and scalar sizes, device buffers, unpack counters, repeated launches,
timing calls and result decoding. It does not check CuPy, NVRTC or the GPU.
"""

import numpy as np
import pytest

from packedjit import bench, codegen, engine, planner, queries, result, sqlfront
from packedjit.codegen import Options

CONFIGS = [
    (Options("P"), None),
    (Options("A", late_unpack=True), "chunked"),
    (Options("C", True, True), None),
    (Options("C", True, True, True, plan="warp", merge_ranges=True, zone_skip=True), None),
    (Options("A", plan="rank", zone_skip=True, local_limit=0), "uniform"),
]


@pytest.mark.parametrize("options, layout", CONFIGS, ids=[o.label + (f"/{l}" if l else "") for o, l in CONFIGS])
@pytest.mark.parametrize("name", sorted(queries.TPCH))
def test_cuda_backend_matches_duckdb(cat, duck, fake_gpu, name, options, layout):
    sql = queries.TPCH[name]
    bound, rows = engine.run_query(sql, cat, "cuda", options, layout)
    assert result.rows_match(bound, rows, duck.execute(sql).fetchall())
    launch = fake_gpu.launches[-1]
    assert launch["block"] == (256,) and launch["grid"][0] >= 1


def test_counters_and_repeats(sorted_cat, fake_gpu):
    c = sorted_cat
    bound = sqlfront.bind(queries.TPCH_Q6, c)
    opt = Options("C", True, True, plan="warp", merge_ranges=True, zone_skip=True, count_unpacks=True)
    kernel = codegen.generate(bound, c, opt)
    gpu = engine.gpu_runtime()
    counts = np.zeros(len(kernel.columns), dtype=np.uint64)
    raw, seconds = gpu.run(kernel, bound, c, repeats=3, counters=counts)
    assert len(seconds) == 3 and all(s >= 0 for s in seconds)
    # Counters and the result are reset before every repeat, not accumulated.
    work = planner.simulate(bound, c, kernel.plan, True, True)
    assert dict(zip(kernel.columns, counts.tolist())) == work.reads
    assert int(raw[0, 0]) == work.passed
    assert "Fake GPU" in gpu.describe()
    with pytest.raises(ValueError):
        gpu.run(kernel, bound, c, block=100)


def test_device_columns_are_cached_and_freed(cat, fake_gpu):
    bound = sqlfront.bind(queries.TPCH_Q6, cat)
    gpu = engine.gpu_runtime()
    gpu.run(codegen.generate(bound, cat, Options("C")), bound, cat)
    cached = len(gpu._device)
    gpu.run(codegen.generate(bound, cat, Options("C", True, True)), bound, cat)
    assert len(gpu._device) == cached  # same columns, same layout: no new copies
    gpu.free()
    assert not gpu._device


def test_scalar_sizes_are_checked(cat, fake_gpu):
    # The stand-in rejects a scalar of the wrong size, as a real GPU would
    # silently misread it. gpu.py must pass int32 for int and int64 for long long.
    bound = sqlfront.bind(queries.TPCH_Q6, cat)
    kernel = codegen.generate(bound, cat, Options("A"))
    fn = fake_gpu.RawModule(code=kernel.source)
    fn.compile()
    k = fn.get_function(kernel.name)
    args = engine.gpu_runtime().device_args(kernel, cat, fake_gpu.asarray(np.zeros(2, np.uint64)), "uniform")
    bad = tuple(int(a) if isinstance(a, np.generic) else a for a in args)
    with pytest.raises(TypeError):
        k((1,), (32,), bad)


def test_bench_suites_on_cuda_backend(cat, fake_gpu):
    records = bench.run_matrix(cat, "cuda", ["q6"], bench.planner_configs()[:4], repeats=2)
    assert all(r["correct"] for r in records)
    cache = bench.run_cache(cat, "cuda", count=4)
    assert all(r["correct"] for r in cache)
