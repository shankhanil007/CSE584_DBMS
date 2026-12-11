#!/usr/bin/env bash
set -euo pipefail

SF="${1:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="results/gpu-sf${SF}-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
step() { printf '\n== %s\n' "$*"; }
gpu_state() {  # one CSV line: what the GPU was doing at this moment
    printf '%s,' "$1" >> "$OUT/gpu_state.csv"
    nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw \
        --format=csv,noheader >> "$OUT/gpu_state.csv" || echo "unavailable" >> "$OUT/gpu_state.csv"
}
echo "moment,timestamp,pstate,sm_clock,mem_clock,temperature,power" > "$OUT/gpu_state.csv"

step "1. environment"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
python - <<'PY' | tee "$OUT/cupy.txt"
import cupy
props = cupy.cuda.runtime.getDeviceProperties(0)
name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
print(f"CuPy {cupy.__version__}, CUDA runtime {cupy.cuda.runtime.runtimeGetVersion()}, "
      f"{name}, compute capability {props['major']}.{props['minor']}")
print(f"L2 cache {props.get('l2CacheSize', 0) / 2**20:.1f} MiB, "
      f"{props.get('multiProcessorCount', '?')} SMs, memory bus {props.get('memoryBusWidth', '?')} bits")
PY
pytest -q | tail -3 | tee "$OUT/pytest.txt"

step "2. data (scale factor $SF)"
for ORDER in tpch sorted:l_shipdate shuffled; do
    D="data/sf${SF}_${ORDER%%:*}"
    [ -f "$D/catalog.json" ] || packedjit prepare --sf "$SF" --out "$D" --order "$ORDER"
done
packedjit info --data "data/sf${SF}_tpch" | tee "$OUT/info.txt"

step "3. correctness on the GPU (stops here if anything differs from DuckDB)"
D="data/sf${SF}_tpch"
packedjit query --data "$D" --tpch q6 --backend cuda --check --level P
packedjit query --data "$D" --tpch q6 --backend cuda --check --level C --encoded --late \
    --plan warp --merge --zone --count 2>&1 | tee "$OUT/q6_counts.txt"
packedjit query --data "$D" --tpch q6 --backend cuda --check --level C --encoded --late \
    --plan warp --merge --zone --split warp --narrow --count 2>&1 | tee "$OUT/q6_counts_grouped.txt"
packedjit query --data "$D" --tpch q1 --backend cuda --check --level C --encoded --late --plan warp
for R in thread warp block; do
    for A in switch index; do
        packedjit query --data "$D" --tpch q1 --backend cuda --check --reduce "$R" --acc "$A" > /dev/null
    done
done
packedjit query --data "$D" --tpch q1 --backend cuda --check --narrow > /dev/null
packedjit fuzz --data "$D" --backend cuda --count 50 --seed 1 | tee "$OUT/fuzz.txt"

step "4. experiments"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader -lms 500 > "$OUT/gpu_trace.csv" 2>/dev/null &
TRACE=$!
trap 'kill $TRACE 2>/dev/null || true' EXIT
gpu_state "before warm-up"
python - <<'PY'
import time
import cupy
x = cupy.ones(1 << 26, dtype=cupy.float32)
end = time.time() + 15
while time.time() < end:
    (x * 1.0001).sum()
cupy.cuda.Device().synchronize()
PY
gpu_state "after warm-up"
for O in tpch sorted shuffled; do
    D="data/sf${SF}_${O}"
    packedjit plan --data "$D" --tpch q6 --zone | tee "$OUT/plan_${O}.txt"
    for SUITE in planner reduce; do
        gpu_state "before ${SUITE} ${O}"
        packedjit bench --data "$D" --backend cuda --suite "$SUITE" --variants --repeats 25 \
            --out "$OUT/${SUITE}_${O}.csv" | tee "$OUT/${SUITE}_${O}.txt"
        gpu_state "after ${SUITE} ${O}"
    done
done
gpu_state "before levels"
packedjit bench --data "data/sf${SF}_tpch" --backend cuda --suite levels --repeats 25 \
    --out "$OUT/levels.csv" | tee "$OUT/levels.txt"
gpu_state "before cache"
packedjit bench --data "data/sf${SF}_tpch" --backend cuda --suite cache --count 50 \
    --out "$OUT/cache.csv" | tee "$OUT/cache.txt"
gpu_state "after cache"
packedjit bench --data "data/sf${SF}_tpch" --suite duckdb --variants --repeats 25 --workdir "$OUT/duckdb_work" \
    --out "$OUT/duckdb.csv" | tee "$OUT/duckdb.txt"
gpu_state "before cudf"
packedjit bench --data "data/sf${SF}_tpch" --suite cudf --variants --repeats 25 \
    --out "$OUT/cudf.csv" | tee "$OUT/cudf.txt"
gpu_state "after cudf"
kill $TRACE 2>/dev/null || true  # it may have exited; the report must still run

step "5. inside the kernels (SASS, registers, Nsight Compute if allowed)"
for O in tpch sorted; do
    scripts/inspect_gpu.sh "data/sf${SF}_${O}" "$OUT/inspect_${O}" || echo "inspection on ${O} incomplete"
done

step "6. midterm hand-written benchmark"
if command -v nvcc >/dev/null; then
    (
        cd prototype
        python planner_and_packer.py
        python verify_prototype.py
        CCBIN=()
        for C in g++-14 g++-13 g++-12; do
            if command -v "$C" >/dev/null; then CCBIN=(-ccbin "$C"); break; fi
        done
        echo "nvcc host compiler: ${CCBIN[*]:-default ($(g++ --version | head -1))}"
        nvcc "${CCBIN[@]}" -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu \
            || nvcc "${CCBIN[@]}" -O3 -arch=compute_90 benchmark_gpu.cu -o benchmark_gpu \
            || { echo "nvcc failed: if the errors are in /usr/include/c++/15, run 'sudo apt install g++-14' and rerun"; exit 1; }
        ./benchmark_gpu
    ) 2>&1 | tee "$OUT/prototype_benchmark.txt"  # 2>&1 keeps nvcc and run-time errors in the file
else
    echo "nvcc not found: skipped (only this step needs it)"
fi

step "done: results in $OUT"
