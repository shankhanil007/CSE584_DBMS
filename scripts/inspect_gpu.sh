#!/usr/bin/env bash
# Look inside the generated kernels on a GPU machine: the machine code the GPU
# runs (SASS), registers and local memory per thread, and, if Nsight Compute
# works, whether each kernel is limited by memory or by instructions.
#
#   source .venv/bin/activate
#   scripts/inspect_gpu.sh data/sf10_tpch results/<run>/inspect_tpch
#
# What it answers (PROJECT_CONTEXT.md, sections 9.9 and 10):
#   - does the unplanned kernel already skip loads the source does not skip?
#   - do staged tests make each column's load wait for the previous test?
#   - does Q1 keep its group totals in local memory (acc=index) or registers (switch)?
#   - does --narrow remove 64-bit instructions from the per-row loop?
#   - memory-bound or instruction-bound (Nsight Compute "SpeedOfLight")?
#
# The binaries come from CuPy's own NVRTC compile (CuPy caches each compiled
# kernel in a .cubin file with a header of its own; the ELF image inside is
# extracted to kernel.cubin), so they are exactly what the benchmarks ran and
# no host compiler is involved. cuobjdump and ncu come with the CUDA toolkit.
# Every step is optional: a missing tool is reported, not fatal.
set -uo pipefail

D="${1:?usage: scripts/inspect_gpu.sh DATA_DIR [OUT_DIR]}"
OUT="${2:-results/inspect-$(basename "$D")-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
have() { command -v "$1" >/dev/null 2>&1; }

CONFIGS=(
    "q6_P|--tpch q6 --level P"
    "q6_A|--tpch q6 --level A"
    "q6_C|--tpch q6"
    "q6_C_narrow|--tpch q6 --narrow"
    "q6_staged|--tpch q6 --encoded --late --plan warp --merge --zone"
    "q6_grouped|--tpch q6 --encoded --late --plan warp --merge --zone --split warp"
    "q6_grouped_narrow|--tpch q6 --encoded --late --plan warp --merge --zone --split warp --narrow"
    "q1_index|--tpch q1 --acc index"
    "q1_switch|--tpch q1"
)

for entry in "${CONFIGS[@]}"; do
    name="${entry%%|*}"
    read -r -a flags <<< "${entry#*|}"
    dir="$OUT/$name"
    mkdir -p "$dir"
    packedjit show-code --data "$D" "${flags[@]}" > "$dir/kernel.cu"
    CUPY_CACHE_DIR="$dir/cupy_cache" packedjit query --data "$D" "${flags[@]}" --backend cuda --check \
        > "$dir/query.txt" 2>&1 || echo "$name: query failed, see $dir/query.txt"
    cached="$(find "$dir/cupy_cache" -name '*.cubin' 2>/dev/null | head -1)"
    cubin=""
    if [ -n "$cached" ]; then
        # CuPy's cache file is not a bare cubin (the third run's cuobjdump said
        # "does not contain device code"): cut it at the ELF header.
        cubin="$dir/kernel.cubin"
        python - "$cached" "$cubin" <<'PY2' || cubin=""
import sys
data = open(sys.argv[1], "rb").read()
at = data.find(b"\x7fELF")
if at < 0:
    sys.exit(f"no ELF image in {sys.argv[1]}")
open(sys.argv[2], "wb").write(data[at:])
PY2
    fi
    if [ -n "$cubin" ] && have cuobjdump; then
        cuobjdump -res-usage "$cubin" > "$dir/resources.txt" 2>&1
        cuobjdump -sass "$cubin" > "$dir/kernel.sass" 2>&1
    else
        echo "$name: no .cubin in the CuPy cache or no cuobjdump; SASS skipped" | tee "$dir/resources.txt"
    fi
    if have ncu; then
        ncu --target-processes all -k packed_query -c 1 \
            --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats \
            --section Occupancy \
            packedjit query --data "$D" "${flags[@]}" --backend cuda > "$dir/ncu.txt" 2>&1 \
            || echo "$name: ncu failed (performance counters may need admin rights), see $dir/ncu.txt"
    fi
done

# One line per kernel: registers, local memory, and SASS instruction counts.
python - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
print(f"{'kernel':<20}{'REG':>5}{'LOCAL':>7}{'SASS':>7}{'LDG':>6}{'LDL/STL':>9}{'BRA':>6}{'64-bit':>8}  ncu: SM % / memory %")
for d in sorted(p for p in out.iterdir() if p.is_dir()):
    res = (d / "resources.txt").read_text() if (d / "resources.txt").exists() else ""
    reg = re.search(r"REG:(\d+)", res)
    loc = re.search(r"LOCAL:(\d+)", res)
    sass = (d / "kernel.sass").read_text() if (d / "kernel.sass").exists() else ""
    ops = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", sass)
    count = lambda *names: sum(any(o.startswith(n) for n in names) for o in ops)
    wide = sum(".64" in o or o.startswith(("IADD3.X", "IMAD.WIDE", "SHF")) for o in ops)
    ncu = (d / "ncu.txt").read_text() if (d / "ncu.txt").exists() else ""
    sm = re.search(r"Compute \(SM\) Throughput\s+%\s+([\d.]+)", ncu)
    mem = re.search(r"Memory Throughput\s+%\s+([\d.]+)", ncu)
    print(f"{d.name:<20}{reg.group(1) if reg else '?':>5}{loc.group(1) if loc else '?':>7}{len(ops):>7}"
          f"{count('LDG'):>6}{count('LDL', 'STL'):>9}{count('BRA'):>6}{wide:>8}  "
          f"{sm.group(1) if sm else '-'} / {mem.group(1) if mem else '-'}")
PY
echo "inspection written to $OUT"
