#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export DATA="${1:-data/sf10_tpch}"

if [ -z "${SIRIUS_CONFIG_FILE:-}" ] || [ ! -f "$SIRIUS_CONFIG_FILE" ]; then
    export SIRIUS_CONFIG_FILE=/tmp/sirius_pin_test.yaml
    cat > "$SIRIUS_CONFIG_FILE" <<'EOF'
sirius:
  memory:
    gpu:
      usage_limit_fraction: 0.8
    host:
      capacity_bytes: 4Gi
      initial_number_pools: 4
EOF
fi

OUT="results/sirius-pin-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
cp "$SIRIUS_CONFIG_FILE" "$OUT/sirius_used.yaml"
env | grep -E '^(SIRIUS|PACKEDJIT)_' > "$OUT/environment.txt" || true
{ git rev-parse HEAD; git status --short; } > "$OUT/commit.txt" 2>/dev/null || true

python -X faulthandler - <<'PY' 2>&1 | tee "$OUT/pin_test.txt"
import os
import statistics
import time

import duckdb

from packedjit import baselines, bench, data
from packedjit.catalog import Catalog

DB = "/tmp/pin_test.duckdb"
cat = Catalog.load(os.environ["DATA"])
queries = bench.query_set(cat, ["q6", "q1"])
reference = data.connect_source(cat)
for f in (DB, DB + ".wal"):
    if os.path.exists(f):
        os.remove(f)

con = duckdb.connect(DB)
print("Sirius:", baselines.load_sirius(con), flush=True)
baselines._copy_lineitem(con, cat, baselines.query_columns(cat, queries))
con.execute("checkpoint")
print(f"{cat.n:,} rows, database file {os.path.getsize(DB) / 2**20:.0f} MiB", flush=True)
con.execute("set enable_duckdb_fallback = false")
con.execute("set gpu_execution = true")


def run(label):
    for name, sql in queries:
        times = []
        try:
            for _ in range(30):
                start = time.perf_counter()
                rows = con.execute(sql).fetchall()
                times.append((time.perf_counter() - start) * 1e3)
        except duckdb.Error as err:
            print(f"{label:26} {name}  FAILED: {' '.join(str(err).split())[:400]}", flush=True)
            continue
        ok = baselines._check(cat, sql, rows, reference)
        print(f"{label:26} {name}  first {times[0]:8.1f} ms   median of last 25 "
              f"{statistics.median(times[5:]):7.2f} ms   {'correct' if ok else 'WRONG'}", flush=True)


def gpu_pinned(compression):
    label = f"pinned, compression {'on' if compression else 'off'}"
    try:
        con.execute(f"set pin_table_compression = {'true' if compression else 'false'}")
        print("pin_table:", con.execute(
            "call pin_table(format = 'duckdb', name = 'lineitem', tier = 'gpu')").fetchall(), flush=True)
    except duckdb.Error as err:
        print(f"{label}: pin FAILED: {' '.join(str(err).split())[:400]}", flush=True)
        return
    run(label)
    con.execute("call unpin_table('lineitem')")


run("not pinned")
gpu_pinned(False)
gpu_pinned(True)
run("not pinned again")
print("done", flush=True)
PY

rm -f /tmp/pin_test.duckdb /tmp/pin_test.duckdb.wal
echo "results in $OUT"
