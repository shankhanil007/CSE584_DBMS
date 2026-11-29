"""CPU baseline for experiment E2: time TPC-H Q6 and Q1 in DuckDB.

Same timing method as the GPU runs: 5 warm-up runs, then 25 timed runs,
report the median. Data is generated with DuckDB's own dbgen, so the rows
are the same as in `packedjit prepare` (TPC-H order).

Usage:
    python scripts/duckdb_baseline.py --sf 1  --out results/duckdb-sf1.csv
    python scripts/duckdb_baseline.py --sf 10 --out results/duckdb-sf10.csv --threads 8
"""

import argparse
import csv
import os
import platform
import statistics
import time

import duckdb

from packedjit.queries import TPCH


def time_query(con, sql, warmup, repeats):
    for _ in range(warmup):
        con.execute(sql).fetchall()
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        con.execute(sql).fetchall()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return times_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=float, default=1.0, help="TPC-H scale factor")
    ap.add_argument("--out", default=None, help="CSV file to write")
    ap.add_argument("--queries", nargs="+", default=["q6", "q1"], choices=sorted(TPCH))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=25)
    ap.add_argument("--threads", type=int, default=None,
                    help="DuckDB threads (default: DuckDB's choice, usually all cores)")
    args = ap.parse_args()

    con = duckdb.connect()  # in memory, like the GPU runs keep data resident
    if args.threads:
        con.execute(f"SET threads = {args.threads}")
    con.execute("INSTALL tpch; LOAD tpch")
    t0 = time.perf_counter()
    con.execute(f"CALL dbgen(sf={args.sf})")
    gen_s = time.perf_counter() - t0
    rows = con.execute("select count(*) from lineitem").fetchone()[0]
    threads = con.execute("select current_setting('threads')").fetchone()[0]

    machine = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
    print(f"DuckDB {duckdb.__version__}, {machine}, threads={threads}")
    print(f"lineitem: {rows:,} rows at SF {args.sf:g} (generated in {gen_s:.1f} s)")
    print(f"{'query':6} {'min ms':>9} {'median ms':>10} {'max ms':>9}  first row")

    out_rows = []
    for name in args.queries:
        sql = TPCH[name]
        times = time_query(con, sql, args.warmup, args.repeats)
        first = con.execute(sql).fetchone()
        med = statistics.median(times)
        print(f"{name:6} {min(times):9.3f} {med:10.3f} {max(times):9.3f}  {first}")
        out_rows.append({
            "query": name, "backend": "duckdb-cpu", "sf": args.sf, "rows": rows,
            "threads": threads, "warmup": args.warmup, "repeats": args.repeats,
            "run_ms_min": round(min(times), 4), "run_ms_median": round(med, 4),
            "run_ms_max": round(max(times), 4),
            "duckdb_version": duckdb.__version__, "machine": machine,
        })

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
