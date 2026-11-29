#!/usr/bin/env bash
# Everything to run on a GPU machine, in order. Stops at the first failure.
#
#   source .venv/bin/activate          # with packedjit and CuPy installed
#   scripts/run_gpu.sh [SF]            # scale factor, default 1
#
# Writes results/gpu-<SF>-<timestamp>/. results/ is git-ignored; commit the
# CSV and text files with `git add -f results/gpu-*/`.
#
# Order of work:
#   1. environment report and the CPU test suite (must pass before anything else)
#   2. TPC-H at the given scale factor in three row orders
#   3. correctness on the GPU: Q6 plain and planned, Q1, 50 random queries
#   4. experiments: planner report, E1 planner suite with Q6 variants (all three
#      orders), the October levels matrix, E3 kernel cache
#   5. the midterm hand-written benchmark (prototype/benchmark_gpu.cu), if nvcc exists
set -euo pipefail

SF="${1:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="results/gpu-sf${SF}-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
step() { printf '\n== %s\n' "$*"; }

step "1. environment"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
python - <<'EOF' | tee "$OUT/cupy.txt"
import cupy
props = cupy.cuda.runtime.getDeviceProperties(0)
name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
print(f"CuPy {cupy.__version__}, CUDA runtime {cupy.cuda.runtime.runtimeGetVersion()}, "
      f"{name}, compute capability {props['major']}.{props['minor']}")
EOF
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
packedjit query --data "$D" --tpch q1 --backend cuda --check --level C --encoded --late --plan warp
packedjit fuzz --data "$D" --backend cuda --count 50 --seed 1 | tee "$OUT/fuzz.txt"

step "4. experiments"
for O in tpch sorted shuffled; do
    D="data/sf${SF}_${O}"
    packedjit plan --data "$D" --tpch q6 --zone | tee "$OUT/plan_${O}.txt"
    packedjit bench --data "$D" --backend cuda --suite planner --variants --repeats 25 \
        --out "$OUT/planner_${O}.csv" | tee "$OUT/planner_${O}.txt"
done
packedjit bench --data "data/sf${SF}_tpch" --backend cuda --suite levels --repeats 25 \
    --out "$OUT/levels.csv" | tee "$OUT/levels.txt"
packedjit bench --data "data/sf${SF}_tpch" --backend cuda --suite cache --count 50 \
    --out "$OUT/cache.csv" | tee "$OUT/cache.txt"

step "5. midterm hand-written benchmark"
if command -v nvcc >/dev/null; then
    (
        cd prototype
        python planner_and_packer.py
        python verify_prototype.py
        # An nvcc older than the GPU (for example CUDA 12.4 on an RTX 50-series)
        # cannot build native code for it. Fall back to PTX for compute 9.0,
        # which the driver compiles for the GPU when the program starts.
        nvcc -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu \
            || nvcc -O3 -arch=compute_90 benchmark_gpu.cu -o benchmark_gpu
        ./benchmark_gpu
    ) | tee "$OUT/prototype_benchmark.txt"
else
    echo "nvcc not found: skipped (only this step needs it)"
fi

step "done: results in $OUT"
