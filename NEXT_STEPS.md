# Next steps: the third GPU run

CSE 584 project · Adithyan Raja, Shankhanil Borthakur, Jaya Singh · updated 29 November 2026 · branch `shankhanil`

## Where things stand

Two GPU runs (RTX 5070 Ti Laptop, SF 1 and SF 10) matched DuckDB everywhere. The SF 10 run, [results/gpu-sf10-20261129-175603/](results/gpu-sf10-20261129-175603/), showed four problems:

1. **The planner was slower than no planning on unordered rows (about +13%).** It tested every filter separately, and each test makes the next column's load wait. A separate test only saves reads when whole warps (32 rows) drop out, which on unordered rows almost never happens.
2. **Packed kernels seem limited by instructions, not memory.** All their arithmetic was 64-bit, which the GPU does in two or more steps.
3. **Zone skipping (block skip) helped only 6 of 31 sorted-data queries and made 13 of them 5–27% slower.** The check ran on every row instead of once per chunk.
4. **Q1's group totals sat in slow per-thread memory.**

All four are now changed in the code, with the old behaviour kept as an option so this run can compare old and new side by side. The run also adds the E2 baselines (DuckDB, and cuDF if it installs) and a look inside the compiled kernels. Details and the predictions this run checks: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), section 9.10.

## 1. Before the run (Adithyan, about 10 minutes)

```sh
cd CSE584_DBMS
git pull                               # new code on branch shankhanil
source .venv/bin/activate
pip install -e '.[dev]'                # now also installs pandas
sudo apt install g++-14                # for the hand-written benchmark: GCC 15 is too new for CUDA 12.8
```

Optional, for the cuDF baseline (E2). If it fails, skip it; the run continues without it.

```sh
pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12
python -c "import cudf; print(cudf.__version__)"
```

This is the RAPIDS pip pattern. Check docs.rapids.ai/install for the current command; WSL2 and RTX 50-series support are not verified.

Optional, for Nsight Compute numbers: in the Windows NVIDIA Control Panel, *Desktop > Enable Developer Settings*, then *Developer > Manage GPU Performance Counters > Allow access to all users*. If `ncu` still fails, the run records why and continues.

## 2. The run (keep the laptop plugged in)

```sh
scripts/run_gpu.sh 10        # the numbers that count; about 1.5 to 2 hours
git add -f results/gpu-*/ && git commit -m "GPU results SF 10, third run" && git push

scripts/run_gpu.sh 1         # about 30 minutes
git add -f results/gpu-*/ && git commit -m "GPU results SF 1, third run" && git push
```

New in this run:

- **Planner suite:**
  - the new planner configuration (`+split:warp`), with and without 32-bit arithmetic (`+narrow`);
  - the exact all-rules kernel of the earlier runs (`+zone:row`), for a direct comparison.
- **Levels suite:** 32-bit kernels, and Q1 with the old group totals (`+acc:index`).
- **E2:** `duckdb.csv`, and `cudf.csv` if cuDF is installed.
- **`gpu_trace.csv`:** GPU clock every 0.5 s while the experiments run.
- **`inspect_tpch/` and `inspect_sorted/`:** the GPU machine code (SASS), registers and local memory of nine kernels, and Nsight Compute's summary if allowed. `summary.txt` in each folder has one line per kernel.
- **The hand-written benchmark:** builds with `g++-14` when it is installed.

If the script stops:

| Where it stops | Most likely cause | What to do |
|---|---|---|
| Step 1 (environment, tests) | Missing package | `pip install -e '.[dev]'` and retry |
| Step 3 (correctness) | A new option on the real GPU | Send the full error text to Shankhanil |
| Step 5 (inspection) | Does not stop the run; problems go into `inspect_*/` | Nothing |
| Step 6 (hand-written benchmark) | `g++-14` not installed, or another nvcc error | Send `prototype_benchmark.txt` |
| Finishes | | Push the results |

## 3. What happens with the results (Shankhanil, with Claude)

```sh
packedjit report results/gpu-sf10-<timestamp>
```

This prints every table from the CSVs (medians):
- correctness;
- clocks;
- the reduction;
- the rule ablation;
- planner regret;
- what time follows;
- levels and 32-bit;
- the cache;
- the E2 baselines.

Then check the five predictions at the end of PROJECT_CONTEXT.md section 9.10:

1. The new planner is not slower than the naive packed kernel on TPC-H and shuffled order (regret ≤ 1.05).
2. Zone skipping is no longer slower than no zone skipping.
3. `+narrow` speeds up packed kernels, not plain ones, and Nsight shows packed kernels near the compute limit.
4. Q1 with registers (`switch`) is faster than `acc:index`, and `inspect_*/summary.txt` shows LOCAL 0.
5. DuckDB (and cuDF) times for E2.

A prediction that fails is a finding, not a failure: write down which and why.

## Work that does not need the GPU (in parallel)

| # | Task | Why |
|---|---|---|
| 1 | Try building **Sirius** on the GPU machine (its README); if it does not build, note why. | The GPU baseline named in the proposal (E2). cuDF is the fallback. |
| 2 | Read **GPU-FOR** (SIGMOD 2022) and **FastLanes-GPU** (DaMoN 2024) in full. | The two papers closest to ours; needed before novelty claims. |
| 3 | Check the deck's slide-3 figures (65.3 vs. 17.5 GiB) against Huang et al. | Quoted on our slides but never verified. |
| 4 | Find out the **final report deadline**. | Decides how much stretch work fits. |
| 5 | Start the report outline from PROJECT_CONTEXT.md sections 3, 5 and 9. | The analysis is mostly written; the report needs the third run's numbers. |

## One decision

All new work is on the `shankhanil` branch; `main` is unchanged. When the team is happy with it, merge it into `main` (or open a pull request and review it first).

## What is tested where

| Possible problem | Covered |
|---|---|
| Wrong answer from the generated code | Mac (CPU copy of every kernel, 314 tests, 20 configurations per random query) and GPU (step 3) |
| Kernel reads more data than the planner says | Mac and GPU: kernel counters equal the planner's exact count, including grouped tests and the chunk loop |
| Warp/block reduction, registers for group totals | Mac: one real thread per GPU thread and real barriers; GPU: step 3 |
| CUDA code does not compile | Mac (clang type-check) and GPU (NVRTC compiles every kernel) |
| Local memory, 64-bit instruction counts | Mac: clang PTX (`tests/test_ptx.py`); GPU: `inspect_*/summary.txt` |
| Baselines answer correctly | Mac (DuckDB; pandas in place of cuDF) and GPU (every record checked against DuckDB) |
| Speed | GPU only |
