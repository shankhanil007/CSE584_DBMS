# packedjit

A query compiler that generates fused GPU kernels reading bit-packed columns
directly, with an encoding-aware planner that decides filter order, packed
comparisons, late unpacking and block skipping from catalog facts. Course
project for CSE 584, Fall 2026. **Start with
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**: the complete, current briefing
(spec, status, results, next steps). [HANDOFF.md](HANDOFF.md) is the older
October plan. **What to do now: [NEXT_STEPS.md](NEXT_STEPS.md).**

**Status.** Everything runs and is tested on a laptop without a GPU (332
tests). Three GPU runs (RTX 5070 Ti Laptop, 2026-11-29; SF 1 and SF 10)
matched DuckDB everywhere. In the third, the planner (grouped tests,
`--split warp`, and zone maps checked once per chunk) was 4% faster than the
unplanned packed kernel on TPC-H order, 38% faster on sorted rows and level with it on
shuffled rows, in kernel time. A fourth run (2026-11-30) showed that planning
itself cost more than it saved (up to 363 ms). A fifth, with that fixed (about 1 ms at
5 filters, same kernels), was 4-6x faster end to end than DuckDB on a compressed table,
on all 32 queries; planning still pays for itself on only 4, 11 and 2 of 32 (TPC-H,
sorted, shuffled). Sirius has not run yet: DuckDB's download limit stopped its first
install (fixed), and the second run skipped it. Analysis:
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) sections 9.9-9.14; next steps:
[NEXT_STEPS.md](NEXT_STEPS.md).

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest                      # about 3 minutes; needs a C++ compiler (clang or gcc)
```

On a GPU machine, also install the CuPy wheel that matches its CUDA version,
for example `pip install cupy-cuda12x`. An RTX 50-series (Blackwell) GPU
needs CUDA 12.8 or newer and a recent CuPy release.

## Use

```sh
packedjit prepare --sf 0.1 --out data/sf0.1                   # TPC-H lineitem, encoded
packedjit prepare --sf 0.1 --out data/sf0.1_sorted --order sorted:l_shipdate
packedjit prepare --sf 0.1 --out data/sf0.1_shuffled --order shuffled
packedjit info --data data/sf0.1                              # widths, bases, sizes per column
packedjit plan --data data/sf0.1 --tpch q6 --zone             # the planner's choices, and what each order reads
packedjit query --data data/sf0.1 --tpch q6 --check --encoded --late --plan warp --merge --zone --count
packedjit show-code --data data/sf0.1 --tpch q6 --encoded --late --plan warp --merge
packedjit variants --data data/sf0.1                          # the Q6 variants used by E1
packedjit fuzz --data data/sf0.1 --count 50                   # random queries against DuckDB
packedjit bench --data data/sf0.1 --suite planner --variants --out planner.csv   # E1
packedjit bench --data data/sf0.1 --suite levels --out levels.csv                # specialization matrix
packedjit bench --data data/sf0.1 --suite reduce --variants --out reduce.csv     # atomics: thread vs warp vs block
packedjit bench --data data/sf0.1 --suite cache --count 20 --out cache.csv       # E3
packedjit bench --data data/sf0.1 --suite duckdb --variants --out duckdb.csv     # E2: DuckDB on the CPU, compressed file and in memory
packedjit bench --data data/sf0.1 --suite cudf --variants --out cudf.csv         # E2: cuDF on the GPU (if installed)
packedjit bench --data data/sf0.1 --suite sirius --variants --out sirius.csv     # E2: Sirius on the GPU (Linux, DuckDB >= 2.0.1)
packedjit bench --data data/sf0.1 --backend cuda --suite endtoend --variants     # ours, SQL in, rows out
scripts/run_sirius.sh 10                                                        # GPU machine: Sirius vs DuckDB vs ours, three row orders
packedjit report results/gpu-sf10-20261129-175603                               # every analysis table, from the CSVs
python tools/ptx_stats.py --data data/sf0.1 --tpch q1 --acc index                # PTX counts (needs an NVPTX clang)
scripts/inspect_gpu.sh data/sf10_tpch results/inspect                           # GPU machine: SASS, registers, Nsight
```

`query`, `fuzz` and `bench` take `--backend`:

| Backend | What runs | Needs |
|---|---|---|
| `numpy` | A separate NumPy executor. Does not use the code generator. | nothing |
| `twin` (default) | The generated kernel source, compiled as ordinary C++ and run on the CPU. | a C++ compiler |
| `cuda` | The generated kernel source, compiled by NVRTC and run on the GPU. | CuPy and a GPU |

`--check` compares the answer with DuckDB on the same rows.

## What the generator can vary

| Flag | Meaning | Planner rule |
|---|---|---|
| `--level P` | Plain: uncompressed arrays. The baseline. | |
| `--level A` | Width and base read from metadata arrays while the kernel runs. `--layout uniform` or `chunked`. | |
| `--level C` | Width and base written into the kernel source as constants. | |
| `--plan sql\|selectivity\|rank\|warp` | Test range filters one at a time ("stages"), unpacking each column just before its test, in this order: query order, most selective first, cheapest per thread, or cheapest per warp (from zone maps). `off` (default) tests the whole WHERE at once. | ① |
| `--merge` | Test `lo <= x <= hi` as one unsigned comparison. Needs `--plan`. | ② |
| `--encoded` | Compare packed codes with pre-shifted constants, never adding the base back. Level C only. | ③ |
| `--late` | Unpack non-filter columns only for rows that pass. | ④ |
| `--zone` | Skip a whole chunk when its min/max shows no row can pass. Needs `--plan`. | ⑤ |
| `--const-args` | Pass WHERE constants as kernel arguments, so one compiled kernel serves many constants. | |
| `--count` | Count the values each column unpacks (instrumentation). | |
| `--reduce thread\|warp\|block` | How each thread's totals reach the result: an atomic per thread, per warp (after warp shuffles), or per block (after shared memory; default). | |
| `--split each\|warp` | `each` (default): one test per stage. `warp`: stages share one test unless a separate test drops at least half of the warps that reached it; the planner's choice since the second GPU run. Needs `--plan`. | ① |
| `--zone-check chunk\|row` | With `--zone`: test the zone map once per chunk and skip the chunk whole (default), or on every row (the loop of the first two GPU runs). | ⑤ |
| `--narrow` | 32-bit row index, packed reads and packed comparisons where the catalog shows they fit; sums stay 64-bit. | ③ |
| `--acc switch\|index` | GROUP BY totals: a `switch` on the group keeps them in registers (default); `index` is the old array indexed by group (local memory). | |

Level B (a `switch` over pre-built unpackers) is not implemented.

`prepare --order` stores the rows in TPC-H order (default), sorted by a
column, or shuffled, so experiments can see how row order changes warp-level
work and block skipping. DuckDB's copy keeps TPC-H order; answers do not
depend on row order.

## How the code is organised

| File | Role |
|---|---|
| `packedjit/bitpack.py` | Pack and unpack integers of 0 to 32 bits into 64-bit words. |
| `packedjit/encoder.py` | Choose base and width, per column or per chunk. Dictionaries. |
| `packedjit/catalog.py` | Encoded columns on disk: `catalog.json` plus `.npy` files, including per-chunk min/max (zone maps). |
| `packedjit/data.py` | Generate TPC-H with DuckDB, export `lineitem` as integers, apply a row order. |
| `packedjit/sqlfront.py` | Parse SQL (sqlglot), bind to the catalog, fold constants, track decimal scale, refuse sums that could overflow 64 bits. |
| `packedjit/planner.py` | The encoding-aware planner: range stages, orders, cost models, and an exact count of what a kernel reads (per thread and per warp). |
| `packedjit/codegen.py` | Generate the kernel source. |
| `packedjit/twin.py` | Compile that source as C++ with a small CUDA shim and run it on the CPU. |
| `packedjit/numpy_ref.py` | Independent reference executor. |
| `packedjit/gpu.py` | CuPy runtime: NVRTC compile, cache, transfer, launch, CUDA-event timing. Ran on an RTX 5070 Ti Laptop GPU (SF 1). |
| `packedjit/result.py` | Turn raw accumulators into rows; compare rows with DuckDB. |
| `packedjit/engine.py` | Run one query or kernel on a chosen backend. |
| `packedjit/fuzz.py` | Random-query tester (20 configurations per query, planner included). |
| `packedjit/variants.py` | Q6 variants: 1 to 5 filters, 1% to 90% pass rate (experiment E1). |
| `packedjit/bench.py` | Experiment suites (levels, planner, reduce, cache, duckdb, cudf) and CSV output. |
| `packedjit/baselines.py` | E2: the same queries in DuckDB (CPU), Sirius and cuDF (GPU), and our engine end to end; pandas stands in for cuDF, plain DuckDB for Sirius, in tests. |
| `packedjit/report.py` | `packedjit report`: every analysis table from a results folder (medians, labelled derived). |
| `packedjit/queries.py` | TPC-H queries 1 and 6. |
| `prototype/` | The midterm planner prototype, its recorded outputs, and the hand-written GPU benchmark `benchmark_gpu.cu`. See `prototype/README.md`. |
| `scripts/run_gpu.sh` | Everything to run on a GPU machine, in order. |
| `scripts/run_sirius.sh` | GPU machine: Sirius, DuckDB and our engine on the same queries in three row orders, then `packedjit report`. |
| `scripts/inspect_gpu.sh` | GPU machine: SASS, registers and local memory of key kernels (from CuPy's NVRTC cache), Nsight Compute if allowed. |
| `tools/ptx_stats.py` | Compile kernels to PTX with clang's NVPTX back end and count instructions, 64-bit operations and local memory. |
| `scripts/greatlakes.sbatch` | Slurm job that runs `run_gpu.sh` on Great Lakes (untested). |
| `tools/cuda_stub/` | Minimal CUDA declarations so clang can type-check CUDA code without the SDK. |
| `tests/fake_cupy.py` | CuPy stand-in that runs `gpu.py`'s kernels on the CPU twin, for tests. |

Everything is an integer inside the engine: dates are days since 1970-01-01,
decimals are scaled integers (`0.06` at scale 2 is `6`), and low-cardinality
strings are codes into a sorted dictionary.

## What is verified without a GPU

- Every configuration's answer against DuckDB, on the CPU twin (TPC-H Q1, Q6,
  Q6 variants, random queries; scale factors 0.01 in tests, 1 by hand).
- The kernel's own unpack counters against `planner.simulate`, and the
  simulation against the midterm prototype's numbers.
- `gpu.py`'s argument order, scalar sizes, buffers, counters and result
  decoding, against `tests/fake_cupy.py`.
- That every generated kernel and `prototype/benchmark_gpu.cu` type-check as
  CUDA (clang's CUDA front end, `tests/test_cuda_syntax.py`).
- The warp and block reductions: the twin runs them with one OS thread per
  CUDA thread and real barriers, at several block sizes.
- With a clang that has the NVPTX target (Homebrew `llvm`), the PTX of the
  kernels (`tests/test_ptx.py`): no local memory for GROUP BY totals, and
  fewer 64-bit instructions per row with `--narrow`.
- The E2 baselines' query translation (pandas in place of cuDF) and DuckDB
  timing harness, against DuckDB's answers.

On the GPU so far: correctness everywhere, timings at SF 1 (old atomics, then
block reduction) and SF 10. Not yet: timings of grouped tests, 32-bit mode,
the chunk loop and register group totals; E2 baselines; SASS and Nsight; and
`prototype/benchmark_gpu.cu` (needs `g++-14` on the laptop).

## First run on a GPU

```sh
git clone https://github.com/shankhanil007/CSE584_DBMS.git && cd CSE584_DBMS
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]' cupy-cuda12x
scripts/run_gpu.sh 1          # then scripts/run_gpu.sh 10
git add -f results/gpu-*/     # results/ is ignored by default
```

`run_gpu.sh` runs the CPU tests, prepares the data in three row orders,
checks Q6, Q1 and 50 random queries on the GPU against DuckDB (stopping at the
first mismatch), then runs the experiments and the prototype benchmark.
`prepare` downloads DuckDB's TPC-H extension the first time; on a cluster
without internet on compute nodes, run `prepare` once on a login node.

## Known limits

- One table, no joins, no NULLs, no variable-length strings (`l_comment` is skipped).
- Values wider than 32 bits after subtracting the base are not supported.
- `GROUP BY` works on columns with a small value range (dictionary columns, flags, small integers).
- Sums are 64-bit. A query whose sum or arithmetic could exceed 64 bits on the
  loaded data (bounded from catalog min/max) is refused, not answered wrongly.
  TPC-H Q1 is safe up to about 81 million rows (SF 13).
- Timings from the `twin` backend come from a CPU emulation. They show the harness works and are not results.
