"""Experiment matrix and CSV output.

Runs every (query, configuration) pair on one backend and records code
generation time, compile time, run times, device bytes and correctness
against DuckDB.

On the "twin" backend the numbers only show that the harness works: compile
time is clang's, and run time is a sequential CPU loop. Only the "cuda"
backend produces results for the report, and that path is untested (gpu.py).
"""

from __future__ import annotations

import csv
import statistics
import time
from dataclasses import dataclass

from . import codegen, data, engine, queries, result, sqlfront, twin
from .catalog import Catalog

FIELDS = ["query", "backend", "config", "level", "layout", "encoded_predicates", "late_unpack",
          "const_args", "rows", "codegen_ms", "compile_ms", "run_ms_min", "run_ms_median",
          "repeats", "data_bytes", "signature", "correct"]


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
    opt = codegen.Options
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
    ]


def _measure(backend: str, kernel, bound, cat, layout, repeats: int):
    """Return ``(raw result, compile seconds, [run seconds])``."""
    if backend == "twin":
        _, compile_s = twin.build(kernel)
        runs = []
        for _ in range(repeats):
            start = time.perf_counter()
            raw = twin.run(kernel, bound, cat, layout)
            runs.append(time.perf_counter() - start)
        return raw, compile_s, runs
    if backend == "cuda":
        gpu = engine.gpu_runtime()
        compile_s = gpu.compile_seconds(kernel)
        gpu.run(kernel, bound, cat, layout)  # warm-up: transfers columns, first launch
        raw, runs = gpu.run(kernel, bound, cat, layout, repeats=repeats)
        return raw, compile_s, runs
    raise ValueError(f"bench backend must be 'twin' or 'cuda', got {backend!r}")


def run_matrix(cat: Catalog, backend: str = "twin", query_names=None, configs=None,
               repeats: int = 5) -> list[dict]:
    """Run the matrix and return one record per (query, configuration)."""
    query_names = list(query_names or queries.TPCH)
    configs = configs or default_configs()
    records = []
    con = data.connect_source(cat)
    try:
        for name in query_names:
            sql = queries.TPCH[name]
            expected = con.execute(sql).fetchall()
            for cfg in configs:
                start = time.perf_counter()
                bound = sqlfront.bind(sql, cat)
                kernel = codegen.generate(bound, cat, cfg.options)
                codegen_s = time.perf_counter() - start
                raw, compile_s, runs = _measure(backend, kernel, bound, cat, cfg.layout, repeats)
                rows = result.finalize(bound, raw, cat)
                records.append({
                    "query": name,
                    "backend": backend,
                    "config": cfg.label,
                    "level": cfg.options.level,
                    "layout": codegen.layout_for(cfg.options, cfg.layout),
                    "encoded_predicates": int(cfg.options.encoded_predicates),
                    "late_unpack": int(cfg.options.late_unpack),
                    "const_args": int(cfg.options.const_args),
                    "rows": cat.n,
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
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def format_table(records: list[dict]) -> str:
    header = f"{'query':<6}{'config':<26}{'codegen ms':>11}{'compile ms':>12}{'run ms':>10}{'MiB':>9}  ok"
    lines = [header, "-" * len(header)]
    for r in records:
        lines.append(
            f"{r['query']:<6}{r['config']:<26}{r['codegen_ms']:>11.2f}{r['compile_ms']:>12.1f}"
            f"{r['run_ms_median']:>10.3f}{r['data_bytes'] / 2**20:>9.2f}  {'yes' if r['correct'] else 'NO'}"
        )
    return "\n".join(lines)
