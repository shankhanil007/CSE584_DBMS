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
        Config(opt("P", narrow=True)),
        Config(opt("C", narrow=True)),
        Config(opt("C", encoded_predicates=True, late_unpack=True, narrow=True)),
        Config(opt("C", acc="index")),
    ]


def planner_configs() -> list[Config]:
    every = dict(late_unpack=True, plan="warp", merge_ranges=True, zone_skip=True)
    return [
        Config(Options("P")),
        Config(Options("P", **every)),
        Config(Options("C")),
        Config(Options("C", late_unpack=True)),
        Config(Options("C", late_unpack=True, plan="sql")),
        Config(Options("C", late_unpack=True, plan="selectivity")),
        Config(Options("C", late_unpack=True, plan="rank")),
        Config(Options("C", late_unpack=True, plan="warp")),
        Config(Options("C", True, True, plan="warp")),
        Config(Options("C", True, True, plan="warp", merge_ranges=True)),
        Config(Options("C", True, **every)),
        Config(Options("A", **every), "uniform"),
        Config(Options("C", True, zone_check="row", **every)),
        Config(Options("C", True, split="warp", **every)),
        Config(Options("C", True, split="warp", narrow=True, **every)),
        Config(Options("C", narrow=True)),
        Config(Options("P", narrow=True)),
        Config(Options("A", split="warp", **every), "uniform"),
    ]


def core_configs() -> list[Config]:
    return [Config(Options("P")), Config(Options("C")), Config(PLANNER_CHOICE)]


def reduce_configs() -> list[Config]:
    every = dict(late_unpack=True, plan="warp", merge_ranges=True, zone_skip=True)
    return [Config(Options("P", reduce=r)) for r in codegen.REDUCTIONS] + \
        [Config(Options("C", reduce=r)) for r in codegen.REDUCTIONS] + \
        [Config(Options("C", True, reduce=r, **every)) for r in codegen.REDUCTIONS]


def _measure(backend: str, kernel, bound, cat, layout, repeats: int):
    if backend == "twin":
        compile_s = twin.compile_seconds(kernel)
        twin.build(kernel)
        runs = []
        for _ in range(repeats):
            start = time.perf_counter()
            raw = twin.run(kernel, bound, cat, layout)
            runs.append(time.perf_counter() - start)
        return raw, compile_s, runs
    if backend == "cuda":
        gpu = engine.gpu_runtime()
        compile_s = gpu.compile_seconds(kernel)
        gpu.run(kernel, bound, cat, layout, repeats=WARMUP)
        raw, runs = gpu.run(kernel, bound, cat, layout, repeats=repeats)
        return raw, compile_s, runs
    raise ValueError(f"bench backend must be 'twin' or 'cuda', got {backend!r}")


def query_set(cat: Catalog, names=None, with_variants: bool = False, seed: int = 0) -> list[tuple[str, str]]:
    names = list(names or queries.TPCH)
    out = [(n, queries.TPCH[n]) for n in names]
    if with_variants:
        out += [(v.name, v.sql) for v in variants.q6_variants(cat, seed=seed)]
    return out


def run_matrix(cat: Catalog, backend: str = "twin", query_names=None, configs=None,
               repeats: int = 5, with_variants: bool = False, seed: int = 0) -> list[dict]:
    configs = configs or default_configs()
    records = []
    con = data.connect_source(cat)
    try:
        for name, sql in query_set(cat, query_names, with_variants, seed):
            expected = con.execute(sql).fetchall()
            for cfg in configs:
                opt = cfg.options
                layout = codegen.layout_for(opt, cfg.layout)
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


def cache_stream(count: int, seed: int = 0) -> list[str]:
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
        twin.build(kernel)
        start = time.perf_counter()
        raw = twin.run(kernel, bound, cat)
        return raw, time.perf_counter() - start
    raw, runs = engine.gpu_runtime().run(kernel, bound, cat)
    return raw, runs[0]


def run_cache(cat: Catalog, backend: str = "twin", count: int = 20, seed: int = 0) -> list[dict]:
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
