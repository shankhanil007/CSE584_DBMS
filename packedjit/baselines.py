"""Existing systems on the same queries, for experiment E2.

- ``duckdb``    DuckDB on the CPU, on a copy of its own ``lineitem`` table in
                the catalog's row order (TPC-H, sorted or shuffled), all CPU
                threads. The SQL text is exactly what our kernels answer.
                Timed twice: ``duckdb-file``, a checkpointed database file
                (compressed), and ``duckdb``, an in-memory copy (uncompressed).
- ``sirius``    Sirius (CIDR 2026), the GPU baseline in the deck: a DuckDB
                extension (``INSTALL sirius; LOAD sirius``, DuckDB >= 2.0.1,
                Linux only) that runs DuckDB queries on the GPU through
                libcudf. The table is pinned on the GPU (``pin_table``), with
                and without Sirius's own compression, and CPU fallback is
                switched off (``enable_duckdb_fallback = false``) so a query
                Sirius cannot run on the GPU fails instead of being timed on
                the CPU. ``sirius-cpu`` is the same process with
                ``gpu_execution = false``; Sirius disables some of DuckDB's
                optimizers when it loads, so ``duckdb-file`` is the plain
                DuckDB number, not this one.
- ``cudf``      RAPIDS cuDF on the GPU, on the plain integer columns our
                level P kernel reads, as DataFrame operations.
- ``endtoend``  our own engine timed like the systems above: SQL text in,
                rows out (bind, plan, generate, kernel-cache hit, launch,
                result copy and decoding), columns already on the GPU. The
                kernel-only times of the other suites leave all of that out.

Timing: 5 warm-up runs, then ``repeats`` timed runs (wall clock around the
query and the fetch of its small result), as in the proposal.
Sirius facts are from its README and docs (github.com/sirius-db/sirius,
read 2026-11-29 and 30) and duckdb.org/docs/2.0/core_extensions/sirius. No query
has run on Sirius yet: its GPU backend did not install in the first attempt, and
the second run (both 2026-11-30) skipped it.

``python -m packedjit.baselines [workdir]`` installs and loads Sirius, prints its
status and saves everything printed to ``<workdir>/sirius_load.txt`` (default
workdir: ``results/sirius-check-<time>``), also if it crashes or is interrupted.
"""

from __future__ import annotations

import operator
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np

from . import data, result, sqlfront
from .catalog import Catalog
from .result import init_raw
from .sqlfront import Arith, BoolConst, BoundQuery, Cmp, Col, Const, Logic, Not

SYSTEMS = ("duckdb", "cudf", "sirius", "endtoend")
WARMUP = 5
FIELDS = ["query", "system", "data_order", "detail", "rows", "run_ms_min", "run_ms_median", "repeats",
          "data_bytes", "correct"]

# Sirius by default claims 95% of GPU memory and pins 90% of host RAM, too
# much for a 12 GB laptop GPU under WSL. Keys from docs/super-sirius/configuration.md.
SIRIUS_GPU_FRACTION = float(os.environ.get("PACKEDJIT_SIRIUS_GPU_FRACTION", "0.8"))
SIRIUS_HOST_BYTES = os.environ.get("PACKEDJIT_SIRIUS_HOST_BYTES", "4Gi")
# ``LOAD sirius`` downloads the GPU backend (sirius_cuda13: 727 MB) on first use.
# httpfs must be loaded first: without it DuckDB 2.0.1 downloads through its
# built-in HTTP client, which rejects any response over 100 MiB. With httpfs,
# http_timeout limits how long a transfer may stall (below 1 KB/s), not its total
# time, so a long one only delays the error (4 tries on each of 2 servers). It is
# per session and the loader installs through the database instance, so it is set
# for both. Measured in PROJECT_CONTEXT.md section 9.14.
SIRIUS_HTTP_TIMEOUT = int(os.environ.get("PACKEDJIT_SIRIUS_HTTP_TIMEOUT", "60"))
SIRIUS_SETUP = ["install httpfs", "load httpfs",  # tests replace this to run without Sirius
                f"set global http_timeout = {SIRIUS_HTTP_TIMEOUT}",
                f"set session http_timeout = {SIRIUS_HTTP_TIMEOUT}",
                "install sirius", "load sirius"]
SIRIUS_STATUS = ("driver_found", "cuda_driver_version", "backend", "backend_loaded", "gpu_execution",
                 "fallback_reason")
PIN_FAILS_FOR_TESTS: list[str] = []  # tests put a failing statement here to exercise a failed pin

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
            "rows": cat.n, "run_ms_min": round(min(runs) * 1e3, 4) if runs else "",
            "run_ms_median": round(statistics.median(runs) * 1e3, 4) if runs else "", "repeats": len(runs),
            "data_bytes": data_bytes, "correct": int(correct)}


def _one_line(err) -> str:
    return " ".join(str(err).split())[:300]


def ordered_copy_sql(cat: Catalog) -> str:
    """SELECT that copies DuckDB's lineitem in the catalog's row order.

    DuckDB's own copy is in TPC-H order (data.py). Sorted catalogs are sorted
    by the same column (ties in TPC-H order); shuffled ones use a hash of the
    row key, a different permutation from the catalog's but equally random.
    """
    order = cat.order
    if order == "tpch":
        return "select * from src.lineitem"
    if order.startswith("sorted:"):
        col = order.split(":", 1)[1]
        if not col.replace("_", "").isalnum():
            raise ValueError(f"bad sort column {col!r}")
        return f"select * from src.lineitem order by {col}, l_orderkey, l_linenumber"
    if order.startswith("shuffled"):
        return "select * from src.lineitem order by hash(l_orderkey, l_linenumber)"
    raise ValueError(f"unknown row order {order!r}")


def query_columns(cat: Catalog, queries) -> list[str]:
    """Every lineitem column the queries read, in table order."""
    used = set()
    for _, sql in queries:
        try:
            used.update(sqlfront.bind(sql, cat).columns)
        except Exception:  # a query we cannot bind fails later, on its own
            continue
    return [c for c in cat.columns if c in used]


def _copy_lineitem(con, cat: Catalog, columns=None) -> None:
    """Copy lineitem in the catalog's row order (only ``columns``, if given)."""
    con.execute(f"attach '{cat.path / data.SOURCE_DB}' as src (read_only)")
    select = ordered_copy_sql(cat)
    if columns:
        select = select.replace("select *", "select " + ", ".join(columns), 1)
    con.execute(f"create table lineitem as {select}")
    con.execute("detach src")


def _check(cat, sql, rows, reference) -> bool:
    return result.rows_match(sqlfront.bind(sql, cat), [tuple(r) for r in rows], reference.execute(sql).fetchall())


# -- DuckDB ----------------------------------------------------------------------


def storage_summary(con) -> str:
    """How DuckDB stores lineitem, e.g. "BitPacking 98%" (share of column segments)."""
    rows = con.execute("select compression, count(*) c from pragma_storage_info('lineitem') "
                       "where segment_type <> 'VALIDITY' group by 1 order by c desc, 1").fetchall()
    total = sum(c for _, c in rows) or 1
    return ", ".join(f"{name} {100 * c / total:.0f}%" for name, c in rows[:3])


def run_duckdb(cat: Catalog, queries: list[tuple[str, str]], repeats: int = 25,
               threads: int | None = None, workdir: str | Path | None = None,
               storages=("file", "memory")) -> list[dict]:
    """Time each query in DuckDB, on a copy in the catalog's row order.

    ``file`` (system ``duckdb-file``) is a checkpointed database file, which
    DuckDB compresses (bit-packing for these columns); the 5 warm-ups bring
    it into memory. It is the baseline to lead with. ``memory`` (system
    ``duckdb``) is an in-memory table, which DuckDB leaves uncompressed
    unless it is checkpointed; it is what the runs before 2026-11-30 timed,
    and was about 1.9x slower on the GPU laptop. ``detail`` records the
    storage DuckDB actually used. ``workdir`` is where the file is written
    (default: a temp dir); it is deleted afterwards.
    """
    own = workdir is None
    workdir = Path(tempfile.mkdtemp(prefix="packedjit-duckdb-") if own else workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / f"duckdb_{cat.order.replace(':', '_')}.duckdb"
    files = (db, Path(str(db) + ".wal"))
    records = []
    try:
        for storage in storages:
            for f in files:
                f.unlink(missing_ok=True)
            con = duckdb.connect(str(db)) if storage == "file" else duckdb.connect()
            try:
                _copy_lineitem(con, cat)
                if storage == "file":
                    con.execute("checkpoint")
                if threads:
                    con.execute(f"set threads = {int(threads)}")
                nthreads = con.execute("select current_setting('threads')").fetchone()[0]
                system = "duckdb-file" if storage == "file" else "duckdb"
                detail = (f"DuckDB {duckdb.__version__}, {nthreads} threads, "
                          f"{'checkpointed file' if storage == 'file' else 'in memory'}, {storage_summary(con)}")
                reference = data.connect_source(cat)
                try:
                    for name, sql in queries:
                        rows, runs = _time(lambda: con.execute(sql).fetchall(), repeats)
                        records.append(_record(name, system, cat, detail, runs, "",
                                               _check(cat, sql, rows, reference)))
                finally:
                    reference.close()
            finally:
                con.close()
    finally:
        for f in files:
            f.unlink(missing_ok=True)
        if own:
            shutil.rmtree(workdir, ignore_errors=True)
    return records


# -- Sirius ----------------------------------------------------------------------


def gpu_memory_used_mib() -> int | None:
    """Device memory in use (nvidia-smi), or None without one."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


def sirius_config(path: Path) -> Path:
    """A sirius.yaml that caps the GPU and pinned host memory Sirius takes."""
    path.write_text("sirius:\n  memory:\n"
                    f"    gpu:\n      usage_limit_fraction: {SIRIUS_GPU_FRACTION}\n"
                    f"    host:\n      capacity_bytes: {SIRIUS_HOST_BYTES}\n")
    return path


class SiriusUnavailable(RuntimeError):
    pass


def load_sirius(con) -> dict:
    """Install and load Sirius; return ``sirius_status()``.

    Raises SiriusUnavailable unless the GPU backend is loaded: ``LOAD sirius``
    itself also succeeds when the backend cannot be installed or loaded, and
    every query then runs on DuckDB's CPU engine (DuckDB's Sirius page).
    """
    for stmt in SIRIUS_SETUP:
        try:
            con.execute(stmt)
        except duckdb.Error as err:
            raise SiriusUnavailable(f"{stmt!r} failed (DuckDB {duckdb.__version__}): {err}") from err
    if not SIRIUS_SETUP:
        return {}
    try:
        row = con.execute(f"select {', '.join(SIRIUS_STATUS)} from sirius_status()").fetchone()
    except duckdb.Error as err:
        raise SiriusUnavailable(f"sirius_status() failed (DuckDB {duckdb.__version__}): {err}") from err
    status = dict(zip(SIRIUS_STATUS, row))
    if not status["backend_loaded"]:
        raise SiriusUnavailable(f"LOAD sirius worked but its GPU backend is not loaded: {status}")
    return status


def check_sirius(workdir: str | Path) -> int:
    """Install and load Sirius under our memory caps and print the outcome; 0 if it can use the GPU."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SIRIUS_CONFIG_FILE", str(sirius_config(workdir / "sirius.yaml")))
    print(f"DuckDB {duckdb.__version__}, http_timeout {SIRIUS_HTTP_TIMEOUT} s", flush=True)
    start = time.perf_counter()
    con = duckdb.connect()
    try:
        status = load_sirius(con)
    except SiriusUnavailable as err:
        print(f"Sirius unavailable after {time.perf_counter() - start:.0f} s: {err}", flush=True)
        return 1
    finally:
        con.close()
    for key, value in status.items():
        print(f"{key}: {value}")
    print(f"Sirius GPU backend loaded in {time.perf_counter() - start:.0f} s", flush=True)
    return 0


def _installed_extensions() -> list[str]:
    """DuckDB extension files on disk, with sizes: did the backend download?"""
    root = Path.home() / ".duckdb" / "extensions"
    files = sorted(f for f in root.glob("**/*.duckdb_extension*") if f.is_file() and f.suffix != ".info")
    return [f"  {f.relative_to(root)} {f.stat().st_size} bytes" for f in files] or ["  none"]


def _machine_facts() -> list[str]:
    """What Sirius needs from the machine: driver libraries, memory, kernel, disk."""
    lines = [f"python {sys.version.split()[0]}, DuckDB {duckdb.__version__}, {platform.platform()}, "
             f"libc {' '.join(platform.libc_ver())}"]
    for cmd, keep in ((["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"],
                       None), (["ldconfig", "-p"], ("libcuda.so.1", "libnvidia-ml.so.1")), (["free", "-m"], None)):
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            out = (done.stdout + done.stderr).splitlines()
        except (OSError, subprocess.SubprocessError) as err:
            out = [f"not available ({err.__class__.__name__})"] if keep is None else []
        if keep:
            out = [line.strip() for line in out if any(k in line for k in keep)] or [f"{', '.join(keep)}: not listed"]
        lines += [f"{cmd[0]}:"] + [f"  {line}" for line in out]
    uring = Path("/proc/sys/kernel/io_uring_disabled")
    lines.append(f"kernel.io_uring_disabled: {uring.read_text().strip() if uring.exists() else 'not present'}")
    lines.append(f"free disk: {shutil.disk_usage(Path.home()).free / 2**30:.0f} GiB")
    return lines


def check_sirius_logged(workdir: str | Path, log: str | Path | None = None, cmd: list[str] | None = None) -> int:
    """Run check_sirius in a child process and save everything it prints.

    Sirius reports from C++ on stderr and can crash the process, so the child's
    raw output is copied to the screen and to ``log`` line by line, between
    facts about the machine and the outcome. Ctrl-C is recorded too. The home
    directory is written as ``~``. Returns the child's exit code, 1 if it
    crashed, 130 if interrupted.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    log = Path(log) if log else workdir / "sirius_load.txt"
    cmd = cmd or [sys.executable, "-u", "-X", "faulthandler", "-m", "packedjit.baselines", "--child", str(workdir)]
    home = str(Path.home())
    with log.open("w") as f:
        def say(line):
            line = line.rstrip("\n")
            line = line.replace(home, "~") if len(home) > 1 else line
            print(line, flush=True)
            f.write(line + "\n")
            f.flush()

        say(f"== Sirius check, {time.strftime('%Y-%m-%d %H:%M:%S')}")
        for line in _machine_facts() + ["extensions before:"] + _installed_extensions() + ["== output"]:
            say(line)
        start = time.perf_counter()
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        try:
            for line in child.stdout:
                say(line)
            code = child.wait()
            if code == 0:
                outcome = "the check passed"
            elif code < 0:
                outcome, code = f"the check crashed (killed by signal {-code}: {_signal_name(-code)})", 1
            else:
                outcome = f"the check failed (exit code {code})"
        except KeyboardInterrupt:
            child.kill()
            child.wait()
            outcome, code = "interrupted with Ctrl-C", 130
        finally:
            child.stdout.close()
        say("== outcome")
        say(f"{outcome} after {time.perf_counter() - start:.0f} s")
        for line in ["extensions after:"] + _installed_extensions():
            say(line)
    print(f"saved in {log}", flush=True)
    return code


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return "unknown"


def run_sirius(cat: Catalog, queries: list[tuple[str, str]], repeats: int = 25,
               workdir: str | Path | None = None, compressions=(True, False),
               cpu_too: bool = True) -> list[dict]:
    """Time each query in Sirius with lineitem pinned on the GPU.

    ``compressions``: pin with Sirius's own compression on, off, or both
    (system names ``sirius`` and ``sirius-raw``). The pinned table must live
    in a database file and be checkpointed first (Sirius README), so it is
    written to ``workdir`` and deleted afterwards. Only the columns the
    queries read are copied and pinned (8 for Q1, Q6 and the variants, out
    of 16): the whole table would not fit on a 12 GB GPU uncompressed, and
    it keeps the GPU-memory comparison with our kernels like for like.
    Raises SiriusUnavailable unless the extension and its GPU backend load.
    """
    own = workdir is None
    workdir = Path(tempfile.mkdtemp(prefix="packedjit-sirius-") if own else workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SIRIUS_CONFIG_FILE", str(sirius_config(workdir / "sirius.yaml")))
    db = workdir / f"sirius_{cat.order.replace(':', '_')}.duckdb"
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    try:
        load_sirius(con)
        _copy_lineitem(con, cat, query_columns(cat, queries))
        con.execute("checkpoint")
        reference = data.connect_source(cat)
        records = []
        try:
            for compress in compressions:
                system = "sirius" if compress else "sirius-raw"
                before = gpu_memory_used_mib()
                try:
                    if SIRIUS_SETUP:
                        con.execute(f"set pin_table_compression = {'true' if compress else 'false'}")
                        con.execute("call pin_table(format = 'duckdb', name = 'lineitem', tier = 'gpu')")
                        con.execute("set enable_duckdb_fallback = false")
                        con.execute("set gpu_execution = true")
                    for stmt in PIN_FAILS_FOR_TESTS:
                        con.execute(stmt)
                except duckdb.Error as err:  # for example out of GPU memory without compression
                    records += [_record(name, system, cat, f"pin_table failed: {_one_line(err)}", [], "", False)
                                for name, _ in queries]
                    continue
                after = gpu_memory_used_mib()
                pinned = (after - before) * 2**20 if before is not None and after is not None else ""
                detail = f"DuckDB {duckdb.__version__}, pinned on GPU, compression {'on' if compress else 'off'}"
                for name, sql in queries:
                    try:
                        rows, runs = _time(lambda: con.execute(sql).fetchall(), repeats)
                    except duckdb.Error as err:  # not supported on the GPU (fallback is off)
                        records.append(_record(name, system, cat, f"failed on GPU: {_one_line(err)}", [], pinned,
                                               False))
                        continue
                    records.append(_record(name, system, cat, detail, runs, pinned,
                                           _check(cat, sql, rows, reference)))
                if SIRIUS_SETUP:
                    con.execute("call unpin_table('lineitem')")
            if cpu_too:
                if SIRIUS_SETUP:
                    con.execute("set gpu_execution = false")
                detail = f"DuckDB {duckdb.__version__} with Sirius loaded, gpu_execution = false"
                for name, sql in queries:
                    try:
                        rows, runs = _time(lambda: con.execute(sql).fetchall(), repeats)
                    except duckdb.Error as err:
                        records.append(_record(name, "sirius-cpu", cat, f"failed: {_one_line(err)}", [], "",
                                               False))
                        continue
                    records.append(_record(name, "sirius-cpu", cat, detail, runs, "",
                                           _check(cat, sql, rows, reference)))
        finally:
            reference.close()
    finally:
        con.close()
        for f in (db, Path(str(db) + ".wal")):  # a copy of lineitem: several GB at SF 10
            if f.exists():
                f.unlink()
        if own:
            shutil.rmtree(workdir, ignore_errors=True)
    return records


# -- our engine, timed like the systems above -----------------------------------------


def run_endtoend(cat: Catalog, queries: list[tuple[str, str]], options, backend: str = "cuda",
                 repeats: int = 25) -> list[dict]:
    """SQL text in, rows out, through our engine, with the kernel already compiled.

    The first (warm-up) run compiles the kernel and copies the columns to the
    device; timed runs then pay binding, planning, code generation, a cache
    lookup, the launch, the result copy and decoding.
    """
    from . import codegen, engine

    con = data.connect_source(cat)
    try:
        records = []
        for name, sql in queries:
            def run():
                return engine.run_query(sql, cat, backend, options)[1]
            rows, runs = _time(run, repeats)
            bound = sqlfront.bind(sql, cat)
            kernel = codegen.generate(bound, cat, options)
            ok = result.rows_match(bound, rows, con.execute(sql).fetchall())
            records.append(_record(name, "endtoend", cat, f"packedjit {options.label} on {backend}", runs,
                                   codegen.data_bytes(kernel, cat), ok))
        return records
    finally:
        con.close()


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
    header = f"{'query':<16}{'system':<12}{'detail':<52}{'run ms':>10}{'MiB':>9}  ok"
    lines = [header, "-" * len(header)]
    for r in records:
        mib = f"{r['data_bytes'] / 2**20:9.2f}" if r["data_bytes"] != "" else f"{'':>9}"
        ms = f"{r['run_ms_median']:>10.3f}" if r["run_ms_median"] != "" else f"{'-':>10}"
        lines.append(f"{r['query']:<16}{r['system']:<12}{r['detail'][:51]:<52}{ms}{mib}"
                     f"  {'yes' if r['correct'] else 'NO'}")
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--child"]:
        raise SystemExit(check_sirius(args[1]))
    raise SystemExit(check_sirius_logged(args[0] if args else time.strftime("results/sirius-check-%Y%m%d-%H%M%S"),
                                         args[1] if len(args) > 1 else None))
