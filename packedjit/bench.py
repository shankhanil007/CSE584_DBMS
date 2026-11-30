"""Experiment harness and CSV output.

Six suites:

- ``levels``   the October matrix: plain against levels A and C, with the
               encoded-predicate, late-unpack and const-args flags.
- ``planner``  experiment E1: the planner's five rules switched on one at a
               time, every filter order, plain against packed, and level A
               against level C with every rule on (specialization).
- ``reduce``   how per-thread totals reach the result: one atomic per
               thread (the first GPU run), per warp, or per block, with and
               without the planner. Run with ``--variants`` to cover pass
               rates from 1% to 90%.
- ``cache``    experiment E3: a stream of Q6 queries with different
               constants, run with no kernel cache, with a cache keyed by
               kernel source, and with the cache plus constants passed as
               kernel arguments.
- ``core``     plain, naive packed and the planner's choice only, for E2
               (``scripts/run_sirius.sh``).
- ``duckdb``   experiment E2: the same queries in DuckDB on the CPU, on a
               compressed database file and an in-memory copy (baselines.py).
- ``cudf``     experiment E2: the same queries in cuDF on the GPU, if it is
               installed (baselines.py).
- ``sirius``   experiment E2: the same queries in Sirius on the GPU (pinned,
               with and without its compression), if it loads (baselines.py).
- ``endtoend`` our engine timed like the systems: SQL in, rows out, with the
               planner's configuration (``PLANNER_CHOICE``).

Timing on the GPU follows the proposal: 5 warm-up launches (the first also
copies the columns to the device), then the timed repeats; report the median.

Every record of the matrix suites (levels, planner, reduce) carries the exact unpack counts
from planner.simulate (values and bits read per row, per thread and per
warp). These do not depend on the hardware, so they are results even on the
``twin`` backend. Timings are results only on the ``cuda`` backend: on the
twin, compile time is the C++ compiler's and run time is a CPU emulation.
"""

from __future__ import annotations

import csv
import random
import statistics
import time
from dataclasses import dataclass

from . import baselines, codegen, data, engine, planner, queries, result, sqlfront, twin, variants
from .catalog import Catalog
from .codegen import Options

SUITES = ("levels", "planner", "reduce", "cache", "core", "duckdb", "cudf", "sirius", "endtoend")
# The planner's configuration in the third GPU run (lowest regret, section 9.11).
PLANNER_CHOICE = Options("C", True, True, plan="warp", merge_ranges=True, zone_skip=True, split="warp",
                         narrow=True)
WARMUP = 5

FIELDS = ["query", "backend", "data_order", "config", "level", "layout", "encoded_predicates",
          "late_unpack", "const_args", "plan", "merge_ranges", "zone_skip", "reduce", "split", "narrow",
          "acc", "stage_order", "tests",
          "rows", "pass_rate", "values_per_row", "thread_bits_per_row", "warp_bits_per_row",
          "chunks_skipped_pct", "codegen_ms", "compile_ms", "run_ms_min", "run_ms_median",
          "repeats", "data_bytes", "signature", "correct"]

CACHE_FIELDS = ["query", "backend", "data_order", "mode", "index", "hit", "compile_ms", "run_ms",
                "total_ms", "signature", "correct"]


@dataclass(frozen=True)
class Config:
    options: codegen.Options
    layout: str | None = None

    @property
    def label(self) -> str:
        layout = codegen.layout_for(self.options, self.layout)
        return f"{self.options.label}/{layout}"


def default_configs() -> list[Config]:
    """Baseline, both levels on identical bytes, and each optimization alone and together."""
    opt = Options
    return [
        Config(opt("P")),
        Config(opt("P", late_unpack=True)),
        Config(opt("A"), "uniform"),
        Config(opt("A", late_unpack=True), "uniform"),
        Config(opt("A"), "chunked"),
        Config(opt("A", late_unpack=True), "chunked"),
        Config(opt("C")),
        Config(opt("C", encoded_predicates=True)),
        Config(opt("C", late_unpack=True)),
        Config(opt("C", encoded_predicates=True, late_unpack=True)),
        Config(opt("C", encoded_predicates=True, late_unpack=True, const_args=True)),
        # Added after the second GPU run: 32-bit arithmetic, and GROUP BY
        # totals indexed by group (the old code) against the new switch.
        Config(opt("P", narrow=True)),
        Config(opt("C", narrow=True)),
        Config(opt("C", encoded_predicates=True, late_unpack=True, narrow=True)),
        Config(opt("C", acc="index")),
    ]


def planner_configs() -> list[Config]:
    """E1: each rule added in turn, every order, and the comparisons around them."""
    every = dict(late_unpack=True, plan="warp", merge_ranges=True, zone_skip=True)
    return [
        Config(Options("P")),  # plain columns, no rules
        Config(Options("P", **every)),  # plain columns, every rule that applies
        Config(Options("C")),  # packed, no rules (the naive kernel)
        Config(Options("C", late_unpack=True)),  # rule 4 alone
        Config(Options("C", late_unpack=True, plan="sql")),  # staged, query order
        Config(Options("C", late_unpack=True, plan="selectivity")),  # midterm prototype's order
        Config(Options("C", late_unpack=True, plan="rank")),  # per-thread cost order
        Config(Options("C", late_unpack=True, plan="warp")),  # rules 1 and 4
        Config(Options("C", True, True, plan="warp")),  # + rule 3
        Config(Options("C", True, True, plan="warp", merge_ranges=True)),  # + rule 2
        Config(Options("C", True, **every)),  # + rule 5: all five
        Config(Options("A", **every), "uniform"),  # all rules, encoding read at run time
        # Added after the second GPU run (SF 10): tests grouped where a split
        # would not drop half the warps, and 32-bit arithmetic. Every config
        # with zone skipping above now tests the zone map once per chunk;
        # "zone:row" keeps the per-row test of the earlier runs.
        Config(Options("C", True, zone_check="row", **every)),  # exactly the all-rules kernel of both GPU runs
        Config(Options("C", True, split="warp", **every)),  # the planner's choice now
        Config(Options("C", True, split="warp", narrow=True, **every)),  # + 32-bit
        Config(Options("C", narrow=True)),  # naive packed, 32-bit
        Config(Options("P", narrow=True)),  # plain, 32-bit index
        Config(Options("A", split="warp", **every), "uniform"),  # specialization with the new planner
    ]


def core_configs() -> list[Config]:
    """The kernels compared with other systems in E2: plain, naive packed, the planner's choice."""
    return [Config(Options("P")), Config(Options("C")), Config(PLANNER_CHOICE)]


def reduce_configs() -> list[Config]:
    """The three reductions, on the naive packed kernel and with every planner rule."""
    every = dict(late_unpack=True, plan="warp", merge_ranges=True, zone_skip=True)
    return [Config(Options("P", reduce=r)) for r in codegen.REDUCTIONS] + \
        [Config(Options("C", reduce=r)) for r in codegen.REDUCTIONS] + \
        [Config(Options("C", True, reduce=r, **every)) for r in codegen.REDUCTIONS]


def _measure(backend: str, kernel, bound, cat, layout, repeats: int):
    """Return ``(raw result, compile seconds, [run seconds])``."""
    if backend == "twin":
        compile_s = twin.compile_seconds(kernel)
        twin.build(kernel)  # load it now, so no run below includes a compile
        runs = []
        for _ in range(repeats):
            start = time.perf_counter()
            raw = twin.run(kernel, bound, cat, layout)
            runs.append(time.perf_counter() - start)
        return raw, compile_s, runs
    if backend == "cuda":
        gpu = engine.gpu_runtime()
        compile_s = gpu.compile_seconds(kernel)
        gpu.run(kernel, bound, cat, layout, repeats=WARMUP)  # warm-up: transfers columns, first launches
        raw, runs = gpu.run(kernel, bound, cat, layout, repeats=repeats)
        return raw, compile_s, runs
    raise ValueError(f"bench backend must be 'twin' or 'cuda', got {backend!r}")


def query_set(cat: Catalog, names=None, with_variants: bool = False, seed: int = 0) -> list[tuple[str, str]]:
    """``(name, sql)`` pairs: TPC-H queries and, optionally, the Q6 variants."""
    names = list(names or queries.TPCH)
    out = [(n, queries.TPCH[n]) for n in names]
    if with_variants:
        out += [(v.name, v.sql) for v in variants.q6_variants(cat, seed=seed)]
    return out


def run_matrix(cat: Catalog, backend: str = "twin", query_names=None, configs=None,
               repeats: int = 5, with_variants: bool = False, seed: int = 0) -> list[dict]:
    """Run every (query, configuration) pair and return one record each."""
    configs = configs or default_configs()
    records = []
    con = data.connect_source(cat)
    try:
        for name, sql in query_set(cat, query_names, with_variants, seed):
            expected = con.execute(sql).fetchall()
            for cfg in configs:
                opt = cfg.options
                layout = codegen.layout_for(opt, cfg.layout)
                # Bind, plan and generate (no compile): the median of 5, after a
                # first call that reads the zone maps from disk.
                times = []
                for _ in range(6):
                    start = time.perf_counter()
                    bound = sqlfront.bind(sql, cat)
                    kernel = codegen.generate(bound, cat, opt, layout)
                    times.append(time.perf_counter() - start)
                codegen_s = statistics.median(times[1:])
                raw, compile_s, runs = _measure(backend, kernel, bound, cat, cfg.layout, repeats)
                rows = result.finalize(bound, raw, cat)
                work = planner.simulate(bound, cat, kernel.plan, opt.late_unpack, opt.zone_skip,
                                        opt.level, layout)
                stage_order = (">".join("+".join(s.col for s in g) for g in kernel.plan.stage_groups())
                               if kernel.plan else "")
                records.append({
                    "query": name,
                    "backend": backend,
                    "data_order": cat.order,
                    "config": cfg.label,
                    "level": opt.level,
                    "layout": layout,
                    "encoded_predicates": int(opt.encoded_predicates),
                    "late_unpack": int(opt.late_unpack),
                    "const_args": int(opt.const_args),
                    "plan": opt.plan,
                    "merge_ranges": int(opt.merge_ranges),
                    "zone_skip": int(opt.zone_skip),
                    "reduce": opt.reduce,
                    "split": opt.split,
                    "narrow": int(opt.narrow and "for (unsigned int i" in kernel.source),
                    "acc": opt.acc,
                    "stage_order": stage_order,
                    "tests": (kernel.plan.groups[-1] + 1 if kernel.plan and kernel.plan.groups
                              else len(kernel.plan.stages) if kernel.plan else ""),
                    "rows": cat.n,
                    "pass_rate": round(work.passed / cat.n, 6) if cat.n else 0.0,
                    "values_per_row": round(work.values_per_row, 4),
                    "thread_bits_per_row": round(work.thread_bits_per_row, 4),
                    "warp_bits_per_row": round(work.warp_bits_per_row, 4),
                    "chunks_skipped_pct": round(100 * work.chunks_skipped / work.nchunks, 2),
                    "codegen_ms": round(codegen_s * 1e3, 4),
                    "compile_ms": round(compile_s * 1e3, 4),
                    "run_ms_min": round(min(runs) * 1e3, 4),
                    "run_ms_median": round(statistics.median(runs) * 1e3, 4),
                    "repeats": repeats,
                    "data_bytes": codegen.data_bytes(kernel, cat, cfg.layout),
                    "signature": kernel.signature,
                    "correct": int(result.rows_match(bound, rows, expected)),
                })
    finally:
        con.close()
    return records


# -- E3: kernel cache -------------------------------------------------------------


def cache_stream(count: int, seed: int = 0) -> list[str]:
    """Q6 with different constants, as a stream of repeated query shapes."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        year = rng.randint(1993, 1997)
        disc = rng.randint(2, 9) / 100
        qty = rng.randint(20, 30)
        out.append(
            "select sum(l_extendedprice * l_discount) as revenue from lineitem "
            f"where l_shipdate >= date '{year}-01-01' and l_shipdate < date '{year + 1}-01-01' "
            f"and l_discount between {disc - 0.01:.2f} and {disc + 0.01:.2f} and l_quantity < {qty}"
        )
    return out


def _compile_seconds(backend: str, kernel) -> float:
    if backend == "twin":
        return twin.compile_seconds(kernel)
    return engine.gpu_runtime().compile_seconds(kernel)


def _run_once(backend: str, kernel, bound, cat) -> tuple:
    if backend == "twin":
        twin.build(kernel)  # load it first, so the run time excludes compiling
        start = time.perf_counter()
        raw = twin.run(kernel, bound, cat)
        return raw, time.perf_counter() - start
    raw, runs = engine.gpu_runtime().run(kernel, bound, cat)
    return raw, runs[0]


def run_cache(cat: Catalog, backend: str = "twin", count: int = 20, seed: int = 0) -> list[dict]:
    """E3: the same stream with no cache, a source-keyed cache, and cache + const args.

    A cache hit costs no compile time. Compile times are measured with a
    fresh compile every time (no compiler-side cache).
    """
    stream = cache_stream(count, seed)
    modes = [("no cache", False, False), ("cache", True, False), ("cache + const args", True, True)]
    records = []
    con = data.connect_source(cat)
    try:
        expected = [con.execute(sql).fetchall() for sql in stream]
        for mode, use_cache, const_args in modes:
            opt = Options("C", True, True, const_args, plan="warp", merge_ranges=True, zone_skip=True)
            seen: set[str] = set()
            for i, sql in enumerate(stream):
                bound = sqlfront.bind(sql, cat)
                kernel = codegen.generate(bound, cat, opt)
                hit = use_cache and kernel.signature in seen
                compile_s = 0.0 if hit else _compile_seconds(backend, kernel)
                seen.add(kernel.signature)
                raw, run_s = _run_once(backend, kernel, bound, cat)
                rows = result.finalize(bound, raw, cat)
                records.append({
                    "query": "q6-stream", "backend": backend, "data_order": cat.order,
                    "mode": mode, "index": i, "hit": int(hit),
                    "compile_ms": round(compile_s * 1e3, 4), "run_ms": round(run_s * 1e3, 4),
                    "total_ms": round((compile_s + run_s) * 1e3, 4), "signature": kernel.signature,
                    "correct": int(result.rows_match(bound, rows, expected[i])),
                })
    finally:
        con.close()
    return records


def break_even_runs(compile_ms: float, run_ms: float, other_compile_ms: float,
                    other_run_ms: float) -> float | None:
    """Runs after which a kernel has repaid its extra compile time.

    Returns None when it never does (it is not faster per run), and 0 when
    it is ahead from the first run.
    """
    saved_per_run = other_run_ms - run_ms
    extra_compile = compile_ms - other_compile_ms
    if extra_compile <= 0 and saved_per_run >= 0:
        return 0.0
    if saved_per_run <= 0:
        return None
    return extra_compile / saved_per_run


def write_csv(records: list[dict], path) -> None:
    if records and "system" in records[0]:
        fields = baselines.FIELDS
    else:
        fields = CACHE_FIELDS if records and "mode" in records[0] else FIELDS
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def format_table(records: list[dict]) -> str:
    if records and "system" in records[0]:
        return baselines.format_table(records)
    if records and "mode" in records[0]:
        return format_cache_table(records)
    header = (f"{'query':<16}{'config':<52}{'vals/row':>9}{'bits/thr':>9}{'bits/warp':>10}"
              f"{'compile ms':>11}{'run ms':>10}{'MiB':>8}  ok")
    lines = [header, "-" * len(header)]
    for r in records:
        lines.append(
            f"{r['query']:<16}{r['config']:<52}{r['values_per_row']:>9.2f}{r['thread_bits_per_row']:>9.2f}"
            f"{r['warp_bits_per_row']:>10.2f}{r['compile_ms']:>11.1f}{r['run_ms_median']:>10.3f}"
            f"{r['data_bytes'] / 2**20:>8.2f}  {'yes' if r['correct'] else 'NO'}"
        )
    return "\n".join(lines)


def format_cache_table(records: list[dict]) -> str:
    header = f"{'mode':<22}{'queries':>8}{'hits':>6}{'compile ms':>12}{'run ms':>10}{'total ms':>11}  ok"
    lines = [header, "-" * len(header)]
    modes = list(dict.fromkeys(r["mode"] for r in records))
    for m in modes:
        rs = [r for r in records if r["mode"] == m]
        lines.append(
            f"{m:<22}{len(rs):>8}{sum(r['hit'] for r in rs):>6}{sum(r['compile_ms'] for r in rs):>12.1f}"
            f"{sum(r['run_ms'] for r in rs):>10.2f}{sum(r['total_ms'] for r in rs):>11.1f}"
            f"  {'yes' if all(r['correct'] for r in rs) else 'NO'}"
        )
    return "\n".join(lines)
