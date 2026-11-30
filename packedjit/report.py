"""Read a results folder written by scripts/run_gpu.sh and print the analysis.

    packedjit report results/gpu-sf10-20261129-175603

Every number printed is derived from the CSV files in the folder (medians of
the timed runs, as the proposal asks). Sections:

1. correctness: every record that ran matched DuckDB
2. clocks: what gpu_state.csv / gpu_trace.csv say about the GPU's clock
3. reduction: per-thread and per-warp atomics against the block reduction
4. E1 ablation: each planner configuration against the naive packed kernel
5. planner regret: the planner's choice against the best configuration tried
6. what time follows: R^2 of time against bits per warp, bits per thread, pass rate
7. levels and 32-bit arithmetic (specialization study), Q1 group totals
8. E3 kernel cache, and the compile-time break-even of level C against A
9. E2: our kernels and our engine end to end against DuckDB, Sirius and cuDF
10. planning overhead: CPU time the planner adds against kernel time it saves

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
            bad = [r for r in recs if r["correct"] != "1"]
            missing = sum(r.get("run_ms_median") == "" for r in bad)
            rows.append([path.name, len(recs), len(bad) - missing, missing])
    return table(["file", "records", "wrong", "not run"], rows)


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
            ratios, wins, compared = [], 0, 0
            for q in queries:
                pool = [med(r) for (qq, c), r in d.items() if qq == q and ("narrow" in c) == narrow]
                if (q, choice) not in d:
                    continue
                naive = d.get((q, NAIVE.replace("/", "+narrow/") if narrow else NAIVE))
                if naive is not None:
                    compared += 1
                    wins += med(d[(q, choice)]) <= med(naive)
                if len(pool) < 2:  # only the choice itself was run: no regret to measure
                    continue
                ratios.append(med(d[(q, choice)]) / min(pool))
            rows.append([o, choice.split("/")[0], gm(ratios) if ratios else "n/a", max(ratios) if ratios else "n/a",
                         f"{wins}/{compared}" if compared else "n/a"])
    return "Planner's choice / best level-C configuration of the same query with the same arithmetic width " \
           "(1.0 = it picked the best; n/a = no other such configuration was run, as in the core suite).\n\n" + \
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


def _system_files(folder: Path, order: str) -> dict:
    """System name -> {query: record} for one row order (old runs: one file, TPC-H order)."""
    out: dict[str, dict] = {}
    for name in ("duckdb", "cudf", "sirius", "endtoend"):  # duckdb holds duckdb-file and duckdb
        recs = load(folder, f"{name}_{order}.csv") or (load(folder, f"{name}.csv") if order == "tpch" else [])
        for r in recs:
            out.setdefault(r["system"], {})[r["query"]] = r
    return out


def _ms(r) -> float | None:
    return float(r["run_ms_median"]) if r and r.get("run_ms_median") not in ("", None) and r["correct"] == "1" else None


def baselines_section(folder: Path) -> str:
    parts = ["Median ms. Ours (kernel): kernel time only, columns on the GPU, compile excluded. "
             "Ours (end to end): SQL in, rows out, kernel cached; compare this one with the other systems. "
             "DuckDB: all CPU threads, same row order; duckdb-file = checkpointed file (compressed, the "
             "fair baseline), duckdb = in-memory copy (uncompressed). Sirius: lineitem pinned on the GPU, "
             "CPU fallback off (sirius = its compression on, sirius-raw = off); sirius-cpu: same process, "
             "gpu_execution off (not a plain DuckDB: Sirius disables some optimizers). cuDF: default allocator, generic DataFrame operations (not tuned)."]
    found = False
    for order in ORDERS:
        systems = _system_files(folder, order)
        if not systems:
            continue
        found = True
        ours = by_key(load(folder, f"planner_{order}.csv"))
        for key, r in by_key(load(folder, "levels.csv")).items():  # Q1 is only in levels
            if order == "tpch":
                ours.setdefault(key, r)
        choice = next((c for c in (GROUPED_NARROW, GROUPED, EACH) if any(k[1] == c for k in ours)), None)
        names = [n for n in ("endtoend", "duckdb-file", "duckdb", "sirius", "sirius-raw", "sirius-cpu", "cudf")
                 if n in systems]
        queries = sorted({q for sys_ in systems.values() for q in sys_})
        rows = []
        for q in queries:
            mine = ours.get((q, choice)) or ours.get((q, NAIVE))
            row = [q, med(ours[(q, "P/plain")]) if (q, "P/plain") in ours else "", med(mine) if mine else ""]
            for n in names:
                r = systems[n].get(q)
                ms = _ms(r)
                row.append(ms if ms is not None else ("failed" if r else ""))
            rows.append(row)
        head = ["query", "ours plain (kernel)", "ours planner (kernel)"] + [
            "ours (end to end)" if n == "endtoend" else n for n in names]
        lines = [f"### {order}", "", table(head, rows), ""]
        for n in names:
            pairs = [(_ms(systems[n].get(q)), ours.get((q, choice))) for q in queries]
            pairs = [(a, med(b)) for a, b in pairs if a and b]
            fails = sum(1 for q in queries if systems[n].get(q) and _ms(systems[n][q]) is None)
            if pairs:
                lines.append(f"- {n}: {gm(a / b for a, b in pairs):.1f}x the time of our planner kernel "
                             f"(gm over {len(pairs)} queries)" + (f"; {fails} failed or wrong" if fails else ""))
        for n in names:
            if n == "endtoend" or "endtoend" not in systems:
                continue
            pairs = [(_ms(systems[n].get(q)), _ms(systems["endtoend"].get(q))) for q in queries]
            pairs = [(a, b) for a, b in pairs if a and b]
            if pairs:
                lines.append(f"- {n}: {gm(a / b for a, b in pairs):.2f}x the time of ours end to end "
                             f"(gm over {len(pairs)} queries); ours faster on "
                             f"{sum(b < a for a, b in pairs)} of {len(pairs)}")
        mem = []
        for q in ("q6", "q1"):
            p_, c_ = ours.get((q, "P/plain")), ours.get((q, NAIVE))
            pinned = {n: systems[n][q]["data_bytes"] for n in ("sirius", "sirius-raw", "cudf")
                      if n in systems and q in systems[n] and systems[n][q]["data_bytes"] not in ("", None)}
            if p_ and c_:
                mem.append(f"- {q} GPU data: ours plain {int(p_['data_bytes']) / 2**20:.0f} MiB, packed "
                           f"{int(c_['data_bytes']) / 2**20:.0f} MiB"
                           + "".join(f", {n} {int(float(v)) / 2**20:.0f} MiB" for n, v in pinned.items()))
        if mem and order == "tpch":
            pinned_any = any("sirius" in line.split("packed", 1)[1] for line in mem)
            lines += ["", "GPU memory (" + ("Sirius: change in nvidia-smi memory.used when the 8 lineitem columns "
                      "the 32 queries read are pinned; " if pinned_any else "") +
                      "ours: each query's columns):"] + mem
        parts.append("\n".join(lines))
    return "\n\n".join(parts) if found else "no baseline files (duckdb*.csv, sirius*.csv, cudf*.csv, endtoend*.csv)"


def _filters(query: str) -> str:
    """Group label: q1, q6, or the number of filters of a Q6 variant."""
    parts = query.split("_")
    return f"{parts[1][:-1]} filters" if len(parts) == 3 and parts[1].endswith("f") else query


def overhead(folder: Path) -> str:
    """What planning costs on the CPU against what it saves on the GPU."""
    rows = []
    for o in ORDERS:
        d = by_key(load(folder, f"planner_{o}.csv"))
        choice = next((c for c in (GROUPED_NARROW, GROUPED, EACH) if any(k[1] == c for k in d)), None)
        queries = [q for q in sorted({q for q, _ in d}) if (q, choice) in d and (q, NAIVE) in d]
        groups: dict[str, list] = {}
        for q in queries:
            a, b = d[(q, choice)], d[(q, NAIVE)]
            added = float(a["codegen_ms"]) - float(b["codegen_ms"])
            groups.setdefault(_filters(q), []).append((float(a["codegen_ms"]), float(b["codegen_ms"]),
                                                       added, med(b) - med(a)))
        groups["all"] = [x for v in groups.values() for x in v]
        for label, v in groups.items():
            if v:
                m = [statistics.median(x[i] for x in v) for i in range(4)]
                rows.append([o, label, len(v), m[0], m[1], m[2], m[3], f"{sum(x[3] > x[2] for x in v)}/{len(v)}"])
    if not rows:
        return "no planner_*.csv with the planner's choice and the naive packed kernel"
    return ("Medians in ms. Generation = bind, plan and generate the source on the CPU, every time a query runs "
            "(compilation excluded; it is cached). Added = the planner's generation minus the naive packed "
            "kernel's; saved = naive kernel time minus the planner's. Pays off = queries where saved > added.\n\n"
            + table(["order", "queries", "n", "generation, planner", "generation, naive", "added (CPU)",
                     "saved (GPU)", "pays off"], rows))


SECTIONS = [("1. Correctness", correctness), ("2. Clocks", clocks), ("3. Reduction", reduction),
            ("4. E1 ablation", ablation), ("5. Planner regret", regret), ("6. What time follows", drivers),
            ("7. Levels, 32-bit, group totals", levels), ("8. E3 kernel cache", cache),
            ("9. E2 baselines", baselines_section), ("10. Planning overhead", overhead)]


def report(folder) -> str:
    folder = Path(folder)
    parts = [f"# Results: {folder.name}"]
    for title, fn in SECTIONS:
        parts.append(f"## {title}\n\n{fn(folder)}")
    return "\n\n".join(parts) + "\n"
