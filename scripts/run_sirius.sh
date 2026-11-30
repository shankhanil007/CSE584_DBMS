#!/usr/bin/env bash
# E2 with Sirius: the same queries in Sirius, DuckDB and our engine, one session.
#
#   source .venv/bin/activate
#   pip install -e '.[dev]'           # DuckDB >= 2.0.1, the first with Sirius as a core extension
#   scripts/run_sirius.sh [SF]         # default 10; uses data/sf<SF>_{tpch,sorted,shuffled}
#
# Writes results/sirius-sf<SF>-<timestamp>/ and prints `packedjit report` for it.
# For each row order (TPC-H, sorted by ship date, shuffled):
#   core_<order>      our kernels: plain, naive packed, the planner's choice (kernel time)
#   endtoend_<order>  our engine: SQL in, rows out, kernel cached (wall clock)
#   duckdb_<order>    DuckDB on the CPU, all threads, same row order (wall clock)
#   sirius_<order>    Sirius with lineitem pinned on the GPU, its compression on and off,
#                     CPU fallback off; then the same process with gpu_execution off
# Q1, Q6 and the 30 Q6 variants; 5 warm-ups and 25 timed runs each; every answer
# is checked against DuckDB. Each suite is its own process, so Sirius (which
# claims GPU memory) and CuPy never share one.
#
# Sirius needs (its README): Linux x86_64 or arm64, glibc >= 2.28, compute
# capability 7.5+, a CUDA 12 driver >= 570.26 (or CUDA 13 >= 580.65), and
# io_uring enabled (kernel.io_uring_disabled=0). Not documented for WSL or the
# RTX 50 series: step 1 says whether it loads. Memory caps for Sirius:
# PACKEDJIT_SIRIUS_GPU_FRACTION (default 0.8), PACKEDJIT_SIRIUS_HOST_BYTES (default 4Gi).
set -euo pipefail

SF="${1:-10}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="results/sirius-sf${SF}-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
step() { printf '\n== %s\n' "$*"; }

step "1. environment"
git rev-parse --abbrev-ref HEAD > "$OUT/commit.txt"; git rev-parse HEAD >> "$OUT/commit.txt"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
df -h . | tee "$OUT/disk.txt"  # each row order writes a temporary copy of 8 lineitem columns (a few GB at SF 10)
uname -a | tee "$OUT/uname.txt"
cat /proc/sys/kernel/io_uring_disabled 2>/dev/null | sed 's/^/kernel.io_uring_disabled = /' | tee -a "$OUT/uname.txt" \
    || echo "kernel.io_uring_disabled: not present" | tee -a "$OUT/uname.txt"
python - <<'PY' 2>&1 | tee "$OUT/sirius_load.txt" || true  # the check below reports a failure
import duckdb
print("DuckDB", duckdb.__version__)
con = duckdb.connect()
con.execute("install sirius")
con.execute("load sirius")
print("Sirius loaded")
PY
grep -q "Sirius loaded" "$OUT/sirius_load.txt" || {
    echo "Sirius did not load; see $OUT/sirius_load.txt and NEXT_STEPS.md"; exit 1; }

step "2. data"
for ORDER in tpch sorted:l_shipdate shuffled; do
    D="data/sf${SF}_${ORDER%%:*}"
    [ -f "$D/catalog.json" ] || packedjit prepare --sf "$SF" --out "$D" --order "$ORDER"
    # Folders from earlier runs were written with DuckDB 1.5; check 2.0.1 reads them.
    python -c "import duckdb, sys; c = duckdb.connect(); c.execute(\"attach '$D/source.duckdb' as s (read_only)\"); \
print('$D', c.execute('select count(*) from s.lineitem').fetchone()[0], 'rows readable by DuckDB', duckdb.__version__)" \
        || { echo "DuckDB $(python -c 'import duckdb; print(duckdb.__version__)') cannot read $D/source.duckdb:"; \
             echo "move it aside (mv $D $D.old) and rerun; the script prepares it again"; exit 1; }
done

step "3. the same queries in every system"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv,noheader -lms 500 > "$OUT/gpu_trace.csv" 2>/dev/null &
TRACE=$!
trap 'kill $TRACE 2>/dev/null' EXIT
for O in tpch sorted shuffled; do
    D="data/sf${SF}_${O}"
    packedjit bench --data "$D" --backend cuda --suite core --variants --queries q1 q6 --repeats 25 \
        --out "$OUT/planner_${O}.csv" | tee "$OUT/core_${O}.txt"
    packedjit bench --data "$D" --backend cuda --suite endtoend --variants --repeats 25 \
        --out "$OUT/endtoend_${O}.csv" | tee "$OUT/endtoend_${O}.txt"
    packedjit bench --data "$D" --suite duckdb --variants --repeats 25 \
        --out "$OUT/duckdb_${O}.csv" | tee "$OUT/duckdb_${O}.txt"
    packedjit bench --data "$D" --suite sirius --variants --repeats 25 --workdir "$OUT/sirius_work" \
        --out "$OUT/sirius_${O}.csv" 2>&1 | tee "$OUT/sirius_${O}.txt" \
        || echo "Sirius failed on ${O}: see $OUT/sirius_${O}.txt (continuing with the next row order)"
done
kill $TRACE 2>/dev/null
rm -f "$OUT"/sirius_work/*.duckdb "$OUT"/sirius_work/*.wal  # left only if Sirius crashed; keep the config
# Sirius logs (from a source build) go to log/; copy them if present.
[ -d log ] && cp -r log "$OUT/sirius_log" || true

step "4. report"
packedjit report "$OUT" | tee "$OUT/report.md"
echo "results in $OUT"
