"""Existing systems on the same queries, for experiment E2.

- ``duckdb``  DuckDB on the CPU, on an in-memory copy of its own ``lineitem``
              table (its own storage format and compression, all CPU
              threads). The SQL text is exactly what our kernels answer.
- ``cudf``    RAPIDS cuDF on the GPU, the fallback named in the plan if
              Sirius cannot be installed. The columns are the same plain
              integers our level P kernel reads (int32 where they fit), so
              cuDF and our kernels start from the same bytes. The query is
              evaluated with ordinary DataFrame operations (filter mask,
              arithmetic, sum or groupby), which is how a cuDF user would
              write it; cuDF runs each operation as its own GPU kernel.

Sirius (CIDR 2026), the GPU baseline in the deck, is not wrapped here: it
is a DuckDB extension that must be built against libcudf on the GPU
machine. If it installs, time the same SQL text through it and add the
numbers by hand.

Timing: 5 warm-up runs, then ``repeats`` timed runs, as in the proposal.
Each run includes moving the (tiny) result back to the host, which for cuDF
also waits for the GPU to finish.
"""

from __future__ import annotations

import operator
import statistics
import time

import duckdb
import numpy as np

from . import data, result, sqlfront
from .catalog import Catalog
from .result import init_raw
from .sqlfront import Arith, BoolConst, BoundQuery, Cmp, Col, Const, Logic, Not

SYSTEMS = ("duckdb", "cudf")
WARMUP = 5
FIELDS = ["query", "system", "data_order", "detail", "rows", "run_ms_min", "run_ms_median", "repeats",
          "data_bytes", "correct"]

_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "<": operator.lt, "<=": operator.le,
        ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne}


def _time(fn, repeats: int) -> tuple[object, list[float]]:
    for _ in range(WARMUP):
        out = fn()
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        runs.append(time.perf_counter() - start)
    return out, runs


def _record(name, system, cat, detail, runs, data_bytes, correct, order=None) -> dict:
    return {"query": name, "system": system, "data_order": order or cat.order, "detail": detail,
            "rows": cat.n, "run_ms_min": round(min(runs) * 1e3, 4),
            "run_ms_median": round(statistics.median(runs) * 1e3, 4), "repeats": len(runs),
            "data_bytes": data_bytes, "correct": int(correct)}


# -- DuckDB ----------------------------------------------------------------------


def run_duckdb(cat: Catalog, queries: list[tuple[str, str]], repeats: int = 25,
               threads: int | None = None) -> list[dict]:
    """Time each query in DuckDB, on an in-memory copy of its own table.

    DuckDB's copy keeps TPC-H row order whatever order the catalog stores
    (see data.py), so the record says ``tpch``.
    """
    con = duckdb.connect()
    try:
        con.execute(f"attach '{cat.path / data.SOURCE_DB}' as src (read_only)")
        con.execute("create table lineitem as select * from src.lineitem")
        con.execute("detach src")
        if threads:
            con.execute(f"set threads = {int(threads)}")
        nthreads = con.execute("select current_setting('threads')").fetchone()[0]
        size = con.execute("select memory_usage from pragma_database_size()").fetchone()[0]
        reference = data.connect_source(cat)
        try:
            records = []
            for name, sql in queries:
                expected = reference.execute(sql).fetchall()
                rows, runs = _time(lambda: con.execute(sql).fetchall(), repeats)
                bound = sqlfront.bind(sql, cat)
                ok = result.rows_match(bound, [tuple(r) for r in rows], expected)
                records.append(_record(name, "duckdb", cat, f"{nthreads} threads, {size} in memory", runs,
                                       "", ok, "tpch"))
        finally:
            reference.close()
    finally:
        con.close()
    return records


# -- DataFrame systems (cuDF; pandas stands in for tests) --------------------------


def evaluate(expr, cols: dict):
    """Evaluate a bound expression over Series (cuDF or pandas) or arrays."""
    if isinstance(expr, Col):
        return cols[expr.name]
    if isinstance(expr, Const):
        return int(expr.value)
    if isinstance(expr, BoolConst):
        return bool(expr.value)
    if isinstance(expr, Arith):
        # Arithmetic in 64 bits, as in our kernels and DuckDB: int32 columns
        # would otherwise overflow (Q1's price * (1 - discount) * (1 + tax)).
        return _OPS[expr.op](_wide(evaluate(expr.left, cols)), _wide(evaluate(expr.right, cols)))
    if isinstance(expr, Cmp):
        return _OPS[expr.op](evaluate(expr.left, cols), evaluate(expr.right, cols))
    if isinstance(expr, Logic):
        out = evaluate(expr.args[0], cols)
        for arg in expr.args[1:]:
            out = (out & evaluate(arg, cols)) if expr.op == "and" else (out | evaluate(arg, cols))
        return out
    if isinstance(expr, Not):
        return ~evaluate(expr.arg, cols)
    raise TypeError(f"cannot evaluate {expr!r}")


def _wide(x):
    """int64 view of an integer Series or array; Python ints are left alone."""
    dtype = getattr(x, "dtype", None)
    if dtype is not None and dtype.kind in "iu" and dtype.itemsize < 8:
        return x.astype("int64")
    return x


def _host(x):
    """A scalar or a small result back on the host (waits for the GPU)."""
    if hasattr(x, "to_pandas"):
        return x.to_pandas()
    return x


def frame_query(lib, bound: BoundQuery, cols: dict) -> np.ndarray:
    """Answer a bound query with DataFrame operations; return raw accumulators.

    ``lib`` is the cudf (or pandas) module and ``cols`` holds its Series.
    """
    n = len(next(iter(cols.values())))
    keep = evaluate(bound.where, cols) if bound.where is not None else None
    if isinstance(keep, bool):
        keep = None if keep else lib.Series(np.zeros(n, dtype=bool))
    raw = init_raw(bound)
    values = {}
    for s, slot in enumerate(bound.slots):
        if slot.func != "count":
            v = _wide(evaluate(slot.expr, cols))
            values[f"s{s}"] = v if not isinstance(v, int) else lib.Series(np.full(n, v, dtype=np.int64))
    if not bound.groups:
        for s, slot in enumerate(bound.slots):
            if slot.func == "count":
                raw[0, s] = int(_host(keep.sum())) if keep is not None else n
                continue
            v = values[f"s{s}"] if keep is None else values[f"s{s}"][keep]
            if len(v) == 0:
                continue
            raw[0, s] = int(_host(getattr(v, slot.func)()))
        return raw
    gid = 0
    for key in bound.groups:
        gid = gid * key.card + (cols[key.col] - key.lo)
    frame = lib.DataFrame({"g": gid, **values})
    if keep is not None:
        frame = frame[keep]
    aggs = {f"s{s}": slot.func for s, slot in enumerate(bound.slots) if slot.func != "count"}
    grouped = frame.groupby("g")
    counts = _host(grouped.size())
    table = _host(grouped.agg(aggs)) if aggs else None
    for g, c in zip(np.asarray(counts.index), np.asarray(counts)):
        raw[int(g), 0] = int(c)
        for s, slot in enumerate(bound.slots):
            if slot.func != "count":
                raw[int(g), s] = int(table.loc[g, f"s{s}"])
    return raw


def load_frame_columns(lib, cat: Catalog, names) -> dict:
    """Plain integer columns (the bytes level P reads) as Series of ``lib``."""
    return {name: lib.Series(cat.plain(name)) for name in names}


def run_frames(cat: Catalog, queries: list[tuple[str, str]], lib, system: str = "cudf",
               repeats: int = 25) -> list[dict]:
    """Time each query with DataFrame operations of ``lib`` (cudf, or pandas in tests)."""
    con = data.connect_source(cat)
    try:
        records = []
        for name, sql in queries:
            bound = sqlfront.bind(sql, cat)
            cols = load_frame_columns(lib, cat, bound.columns)
            nbytes = sum(int(s.memory_usage(index=False)) for s in cols.values())
            raw, runs = _time(lambda: frame_query(lib, bound, cols), repeats)
            rows = result.finalize(bound, raw, cat)
            ok = result.rows_match(bound, rows, con.execute(sql).fetchall())
            version = getattr(lib, "__version__", "?")
            records.append(_record(name, system, cat, f"{lib.__name__} {version}", runs, nbytes, ok))
            del cols
        return records
    finally:
        con.close()


def import_cudf():
    """The cudf module, or None when it is not installed (or has no GPU)."""
    try:
        import cudf  # noqa: F401
        return cudf
    except Exception:  # ImportError, or a CUDA error while loading
        return None


def format_table(records: list[dict]) -> str:
    header = f"{'query':<16}{'system':<8}{'detail':<36}{'run ms':>10}{'MiB':>9}  ok"
    lines = [header, "-" * len(header)]
    for r in records:
        mib = f"{r['data_bytes'] / 2**20:9.2f}" if r["data_bytes"] != "" else f"{'':>9}"
        lines.append(f"{r['query']:<16}{r['system']:<8}{r['detail'][:35]:<36}{r['run_ms_median']:>10.3f}{mib}"
                     f"  {'yes' if r['correct'] else 'NO'}")
    return "\n".join(lines)
