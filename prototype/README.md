# Midterm prototype

The standalone planner prototype and hand-written GPU benchmark shown at the
midterm (2026-11-05, deck slides 8 and 9). Formerly `cse584_initial_results/`.
The planner itself now lives in `packedjit/planner.py`; this folder is kept as
the midterm record and as an independent check on the generated kernels.

| File | What it is |
|---|---|
| `planner_and_packer.py` | Generates TPC-H SF 1 with DuckDB, keeps the four Q6 columns, **sorts rows by `l_shipdate`**, packs them, runs the prototype planner, and writes `generated_q6_constants.cuh` plus 12 `.bin` column files (plain, packed, packed-shuffled; git-ignored). |
| `verify_prototype.py` | Checks the answer against DuckDB, the packed round trip, and counts per-thread and per-warp unpack work on sorted and shuffled rows. |
| `benchmark_gpu.cu` | Seven Q6 kernels (plain; naive with run-time and with compile-time widths; staged in reverse, selectivity and cost order; staged with constants), each packed one on sorted and shuffled rows, plus the share of warps that read `l_extendedprice`. **Never run on a GPU yet**; it type-checks with clang (`tests/test_cuda_syntax.py`). |
| `output_planner.txt`, `output_verify.txt` | The recorded output of the two Python scripts. |

Run, from this folder, on a machine with nvcc:

```sh
python planner_and_packer.py && python verify_prototype.py
nvcc -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu && ./benchmark_gpu | tee output_gpu.txt
```

`scripts/run_gpu.sh` does this as its last step.

## How it relates to packedjit

`packedjit plan --data <sf1 data sorted by l_shipdate> --tpch q6` reproduces
these outputs exactly: the stage counts 909,455 / 248,078 / 114,160, 1.21
values per row, and 17.10 (sorted) and 31.43 (shuffled) bits per row per warp
for the selectivity order. `tests/test_planner.py` re-derives the prototype's
per-warp counting independently and checks it against `planner.simulate`.
