"""Read a results folder written by scripts/run_gpu.sh and print the analysis.

    packedjit report results/gpu-sf10-20261129-175603

Every number printed is derived from the CSV files in the folder (medians of
the timed runs, as the proposal asks). Sections:

1. correctness: every record matched DuckDB
2. clocks: what gpu_state.csv / gpu_trace.csv say about the GPU's clock
3. reduction: per-thread and per-warp atomics against the block reduction
4. E1 ablation: each planner configuration against the naive packed kernel
5. planner regret: the planner's choice against the best configuration tried
6. what time follows: R^2 of time against bits per warp, bits per thread, pass rate
7. levels and 32-bit arithmetic (specialization study), Q1 group totals
8. E3 kernel cache, and the compile-time break-even of level C against A
9. E2: our kernels against DuckDB and cuDF

Folders from older runs lack some files or columns; those sections say so.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

import numpy as np

ORDERS = ("tpch", "sorted", "shuffled")
NAIVE = "C/uniform"
EACH = "C+enc+late+plan:warp+merge+zone/uniform"
EACH_ROW = "C+enc+late+plan:warp+merge+zone+zone:row/uniform"  # the all-rules kernel of the first two runs
GROUPED = "C+enc+late+plan:warp+merge+zone+split:warp/uniform"
GROUPED_NARROW = "C+enc+late+plan:warp+merge+zone+split:warp+narrow/uniform"


def load(folder: Path, name: str) -> list[dict]:
    path = folder / name
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def med(r: dict) -> float:
    return float(r.get("run_ms_median") or r["run_ms"])


def gm(xs) -> float:
    xs = [x for x in xs if x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def by_key(rows: list[dict]) -> dict:
    return {(r["query"], r["config"]): r for r in rows}


def r2(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan")
    a = np.c_[np.ones_like(x), x]
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return float(1 - ((y - a @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def table(header: list[str], rows: list[list]) -> str:
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# -- sections ----------------------------------------------------------------------


def correctness(folder: Path) -> str:
    rows = []
    for path in sorted(folder.glob("*.csv")):
        recs = load(folder, path.name)
        if recs and "correct" in recs[0]:
            rows.append([path.name, len(recs), sum(r["correct"] != "1" for r in recs)])
    return table(["file", "records", "wrong"], rows)


def clocks(folder: Path) -> str:
    out = []
    state = load(folder, "gpu_state.csv")
    if state:
        mhz = [int(r["sm_clock"].split()[0]) for r in state if r.get("sm_clock", "").strip()[:1].isdigit()]
        if mhz:
            out.append(f"gpu_state.csv (between suites): SM clock {min(mhz)}-{max(mhz)} MHz over {len(mhz)} samples")
    trace = folder / "gpu_trace.csv"
    if trace.exists():
        sm, util = [], []
        for line in trace.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7 and parts[2].split()[0].isdigit():
                sm.append(int(parts[2].split()[0]))
                util.append(int(parts[6].split()[0]) if parts[6].split()[0].isdigit() else 0)
        busy = [c for c, u in zip(sm, util) if u >= 50]
        if busy:
            out.append(f"gpu_trace.csv while busy (utilization >= 50%): SM clock median {statistics.median(busy):.0f} MHz, "
                       f"10th-90th percentile {np.percentile(busy, 10):.0f}-{np.percentile(busy, 90):.0f} MHz "
                       f"({len(busy)} samples)")
    return "\n".join(out) or "no clock logs in this folder"


def reduction(folder: Path) -> str:
    rows = []
    for o in ORDERS:
        d = by_key(load(folder, f"reduce_{o}.csv"))
        if not d:
            continue
        queries = sorted({q for q, _ in d})
        for base in ("P/plain", NAIVE, EACH):
            th, wp = base.replace("/", "+red:thread/"), base.replace("/", "+red:warp/")
            pairs = [(med(d[(q, th)]) / med(d[(q, base)]), med(d[(q, wp)]) / med(d[(q, base)]))
                     for q in queries if (q, th) in d and (q, base) in d and (q, wp) in d]
            if pairs:
                rows.append([o, base.split("/")[0], gm(p[0] for p in pairs), max(p[0] for p in pairs),
                             gm(p[1] for p in pairs)])
    return table(["order", "kernel", "thread / block (gm)", "thread / block (max)", "warp / block (gm)"], rows) \
        if rows else "no reduce_*.csv"


def ablation(folder: Path) -> str:
    per_order = {o: by_key(load(folder, f"planner_{o}.csv")) for o in ORDERS}
    per_order = {o: d for o, d in per_order.items() if d}
    if not per_order:
        return "no planner_*.csv"
    configs = list(dict.fromkeys(c for d in per_order.values() for _, c in d))
    rows = []
    for c in configs:
        row = [c]
        for o in ORDERS:
            d = per_order.get(o)
            qs = sorted({q for q, cc in d if cc == c}) if d else []
            row.append(gm(med(d[(q, c)]) / med(d[(q, NAIVE)]) for q in qs) if qs else "")
        rows.append(row)
    return "Time / naive packed (C/uniform), geometric mean over queries; below 1 is faster.\n\n" + \
        table(["config"] + list(ORDERS), rows)


def regret(folder: Path) -> str:
    rows = []
    for o in ORDERS:
        recs = [r for r in load(folder, f"planner_{o}.csv") if r["level"] == "C"]
        if not recs:
            continue
        d = by_key(recs)
        queries = sorted({r["query"] for r in recs})
        for choice in (EACH_ROW, EACH, GROUPED, GROUPED_NARROW):
            if not any((q, choice) in d for q in queries):
                continue
            # The configurations a planner could pick among: same arithmetic
            # width as the choice, so 32-bit kernels are judged against 32-bit.
            narrow = "narrow" in choice
            ratios, wins = [], 0
            for q in queries:
                pool = [med(r) for (qq, c), r in d.items() if qq == q and ("narrow" in c) == narrow]
                if (q, choice) not in d or not pool:
                    continue
                ratios.append(med(d[(q, choice)]) / min(pool))
                naive = d.get((q, NAIVE.replace("/", "+narrow/") if narrow else NAIVE))
                wins += naive is not None and med(d[(q, choice)]) <= med(naive)
            rows.append([o, choice.split("/")[0], gm(ratios), max(ratios), f"{wins}/{len(ratios)}"])
    return "Planner's choice / best level-C configuration of the same query (1.0 = it picked the best).\n\n" + \
        table(["order", "planner configuration", "regret (gm)", "regret (worst)", "not slower than naive"], rows) \
        if rows else "no planner_*.csv"


def drivers(folder: Path) -> str:
    rows = []
    for o in ORDERS:
        recs = [r for r in load(folder, f"planner_{o}.csv") if r["level"] == "C"]
        if not recs:
            continue
        y = [med(r) for r in recs]
        n = [int(r["rows"]) for r in recs]
        warp = [float(r["warp_bits_per_row"]) * k / 8e6 for r, k in zip(recs, n)]
        thread = [float(r["thread_bits_per_row"]) * k / 8e6 for r, k in zip(recs, n)]
        rows.append([o, len(recs), r2(warp, y), r2(thread, y), r2([float(r["pass_rate"]) for r in recs], y)])
    return "R^2 of a straight line: kernel time against MB read per warp, per thread, and pass rate (level C).\n\n" + \
        table(["order", "runs", "warp bits", "thread bits", "pass rate"], rows) if rows else "no planner_*.csv"


def levels(folder: Path) -> str:
    recs = load(folder, "levels.csv")
    if not recs:
        return "no levels.csv"
    rows = [[r["query"], r["config"], med(r), float(r["compile_ms"])] for r in recs]
    out = [table(["query", "config", "run ms (median)", "compile ms"], rows)]
    d = by_key(recs)
    pairs = [("P/plain", "P+narrow/plain"), ("C/uniform", "C+narrow/uniform"),
             ("C+enc+late/uniform", "C+enc+late+narrow/uniform"), ("C/uniform", "C+acc:index/uniform"),
             ("A/uniform", "C/uniform")]
    lines = []
    for q in sorted({r["query"] for r in recs}):
        for a, b in pairs:
            if (q, a) in d and (q, b) in d:
                lines.append(f"- {q}: {b} / {a} = {med(d[(q, b)]) / med(d[(q, a)]):.3f}")
    a, c = d.get(("q6", "A/uniform")), d.get(("q6", "C/uniform"))
    if a and c and med(a) > med(c):
        runs = (float(c["compile_ms"])) / (med(a) - med(c))
        lines.append(f"- break-even of level C against A on q6: {math.ceil(runs)} runs "
                     f"({float(c['compile_ms']):.1f} ms compile / {med(a) - med(c):.3f} ms saved per run)")
    return "\n".join(out + [""] + lines)


def cache(folder: Path) -> str:
    recs = load(folder, "cache.csv")
    if not recs:
        return "no cache.csv"
    rows = []
    for mode in dict.fromkeys(r["mode"] for r in recs):
        rs = [r for r in recs if r["mode"] == mode]
        rows.append([mode, len(rs), sum(int(r["hit"]) for r in rs), sum(float(r["compile_ms"]) for r in rs),
                     sum(float(r["run_ms"]) for r in rs), sum(float(r["total_ms"]) for r in rs)])
    return table(["mode", "queries", "hits", "compile ms", "run ms", "total ms"], rows)


def baselines_section(folder: Path) -> str:
    ours = by_key(load(folder, "planner_tpch.csv"))
    # Q1 is not in the planner suite; take its plain and packed times from levels.
    for key, r in by_key(load(folder, "levels.csv")).items():
        ours.setdefault(key, r)
    systems = {}
    for name in ("duckdb", "cudf"):
        recs = load(folder, f"{name}.csv")
        if recs:
            systems[name] = {r["query"]: r for r in recs}
    if not systems:
        return "no duckdb.csv or cudf.csv"
    queries = sorted({q for s in systems.values() for q in s})
    best_cfgs = [c for c in (GROUPED_NARROW, GROUPED, EACH) if any((q, c) in ours for q in queries)]
    rows = []
    for q in queries:
        row = [q]
        for c in ("P/plain", NAIVE, best_cfgs[0] if best_cfgs else None):
            row.append(med(ours[(q, c)]) if c and (q, c) in ours else "")
        for name in ("duckdb", "cudf"):
            r = systems.get(name, {}).get(q)
            row.append(med(r) if r else "")
        rows.append(row)
    head = ["query", "ours plain", "ours packed", f"ours {best_cfgs[0].split('/')[0] if best_cfgs else '-'}",
            "DuckDB (CPU)", "cuDF (GPU)"]
    mem = []
    for q in ("q6", "q1"):
        p, c = ours.get((q, "P/plain")), ours.get((q, NAIVE))
        cu = systems.get("cudf", {}).get(q)
        if p and c:
            mem.append(f"- {q} GPU data: plain {int(p['data_bytes']) / 2**20:.0f} MiB, packed "
                       f"{int(c['data_bytes']) / 2**20:.0f} MiB"
                       + (f", cuDF {int(cu['data_bytes']) / 2**20:.0f} MiB" if cu and cu["data_bytes"] else ""))
    return ("Median ms, TPC-H row order. Ours: kernel time only (columns already on the GPU, compile "
            "excluded; see section 8). DuckDB: all CPU threads, in-memory table. cuDF: default "
            "allocator, generic DataFrame operations (not tuned).\n\n") + table(head, rows) + ("\n\n" + "\n".join(mem) if mem else "")


SECTIONS = [("1. Correctness", correctness), ("2. Clocks", clocks), ("3. Reduction", reduction),
            ("4. E1 ablation", ablation), ("5. Planner regret", regret), ("6. What time follows", drivers),
            ("7. Levels, 32-bit, group totals", levels), ("8. E3 kernel cache", cache),
            ("9. E2 baselines", baselines_section)]


def report(folder) -> str:
    folder = Path(folder)
    parts = [f"# Results: {folder.name}"]
    for title, fn in SECTIONS:
        parts.append(f"## {title}\n\n{fn(folder)}")
    return "\n\n".join(parts) + "\n"
