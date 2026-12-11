#!/usr/bin/env bash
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
if [ "${SKIP_SIRIUS:-0}" = 1 ]; then
    echo "SKIP_SIRIUS=1: Sirius not installed and not timed" | tee "$OUT/sirius_load.txt"
    LAST=""
    for F in results/sirius-*/sirius_load.txt; do  # the newest saved check, if any
        case "$(head -1 "$F" 2>/dev/null)" in "== Sirius check"*) ;; *) continue ;; esac
        if [ -z "$LAST" ] || [ "$F" -nt "$LAST" ]; then LAST="$F"; fi
    done
    if [ -n "$LAST" ]; then
        { echo "last check, copied from $LAST:"; cat "$LAST"; } >> "$OUT/sirius_load.txt"
        echo "the last check ($LAST) was copied into $OUT/sirius_load.txt"
    else
        echo "no saved check found: run  python -m packedjit.baselines  first, so that the reason is recorded" \
            | tee -a "$OUT/sirius_load.txt"
    fi
else
    python -m packedjit.baselines "$OUT/sirius_work" "$OUT/sirius_load.txt" || {
        echo "Sirius cannot use the GPU; see $OUT/sirius_load.txt (nothing was timed)."
        echo "Keep and commit $OUT: it holds the reason."
        echo "To run everything except Sirius: SKIP_SIRIUS=1 scripts/run_sirius.sh $SF"
        exit 1; }
fi

step "2. data"
for ORDER in tpch sorted:l_shipdate shuffled; do
    D="data/sf${SF}_${ORDER%%:*}"
    [ -f "$D/catalog.json" ] || packedjit prepare --sf "$SF" --out "$D" --order "$ORDER"
    python -c "import duckdb, sys; c = duckdb.connect(); c.execute(\"attach '$D/source.duckdb' as s (read_only)\"); \
print('$D', c.execute('select count(*) from s.lineitem').fetchone()[0], 'rows readable by DuckDB', duckdb.__version__)" \
        || { echo "DuckDB $(python -c 'import duckdb; print(duckdb.__version__)') cannot read $D/source.duckdb:"; \
             echo "move it aside (mv $D $D.old) and rerun; the script prepares it again"; exit 1; }
done

step "3. the same queries in every system"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv,noheader -lms 500 > "$OUT/gpu_trace.csv" 2>/dev/null &
TRACE=$!
trap 'kill $TRACE 2>/dev/null || true' EXIT
for O in tpch sorted shuffled; do
    D="data/sf${SF}_${O}"
    packedjit bench --data "$D" --backend cuda --suite core --variants --queries q1 q6 --repeats 25 \
        --out "$OUT/planner_${O}.csv" | tee "$OUT/core_${O}.txt"
    packedjit bench --data "$D" --backend cuda --suite endtoend --variants --repeats 25 \
        --out "$OUT/endtoend_${O}.csv" | tee "$OUT/endtoend_${O}.txt"
    packedjit bench --data "$D" --suite duckdb --variants --repeats 25 --workdir "$OUT/duckdb_work" \
        --out "$OUT/duckdb_${O}.csv" | tee "$OUT/duckdb_${O}.txt"
    [ "${SKIP_SIRIUS:-0}" = 1 ] || packedjit bench --data "$D" --suite sirius --variants --repeats 25 --workdir "$OUT/sirius_work" \
        --out "$OUT/sirius_${O}.csv" 2>&1 | tee "$OUT/sirius_${O}.txt" \
        || echo "Sirius failed on ${O}: see $OUT/sirius_${O}.txt (continuing with the next row order)"
done
kill $TRACE 2>/dev/null || true  # it may have exited; the report must still run
rm -f "$OUT"/sirius_work/*.duckdb "$OUT"/sirius_work/*.wal "$OUT"/duckdb_work/*.duckdb "$OUT"/duckdb_work/*.wal
[ -d log ] && cp -r log "$OUT/sirius_log" || true

step "4. report"
packedjit report "$OUT" | tee "$OUT/report.md"
echo "results in $OUT"
