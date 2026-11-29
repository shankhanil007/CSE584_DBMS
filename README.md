# packedjit

A query compiler that generates fused GPU kernels reading bit-packed columns
directly, with an encoding-aware planner that decides filter order, packed
comparisons, late unpacking and block skipping from catalog facts. Course
project for CSE 584, Fall 2026. **Start with
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**: the complete, current briefing
(spec, status, results, next steps). [HANDOFF.md](HANDOFF.md) is the older
October plan. **What to do now: [NEXT_STEPS.md](NEXT_STEPS.md).**

**Status.** Everything runs and is tested on a laptop without a GPU (288
tests). The first GPU run (RTX 5070 Ti Laptop, TPC-H SF 1, 2026-11-29) matched
DuckDB everywhere, but its timings were dominated by the final atomics, so the
generator now combines totals per warp and per block first (`--reduce`).
Results: `results/gpu-sf1-20261129-165025/`, explained in
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) section 9.8. Next: rerun
`scripts/run_gpu.sh` (see "First run on a GPU").
CPU baseline (DuckDB) and planner regret results are in `results/duckdb-sf*.csv`
and `docs/results/regret_*.csv`.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest                      # about 70 seconds; needs a C++ compiler (clang or gcc)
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
packedjit regret --data data/sf0.1 --variants --zone --out regret.csv             # planner order vs. best order
packedjit regret --data data/sf0.1_shuffled --stats data/sf0.1_sorted --drift 0.5  # stale statistics
packedjit skew --data data/sf0.1 --out data/sf0.1_skewed --theta 3                 # skewed copy of the data
packedjit regret --data data/sf0.1_skewed --variants --zone                        # regret on skewed data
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
| `packedjit/fuzz.py` | Random-query tester (15 configurations per query, planner included). |
| `packedjit/variants.py` | Q6 variants: 1 to 5 filters, 1% to 90% pass rate (experiment E1). |
| `packedjit/bench.py` | Experiment suites (levels, planner, reduce, cache) and CSV output. |
| `packedjit/regret.py` | Planner regret: tries every filter order and compares the planner's order with the best one. Also tests old statistics (`--drift`, `--stats`) and skewed data (`skew`). |
| `packedjit/queries.py` | TPC-H queries 1 and 6. |
| `scripts/duckdb_baseline.py` | Times Q6 and Q1 in DuckDB on the CPU for E2 (5 warm-up runs, 25 runs, median). |
| `prototype/` | The midterm planner prototype, its recorded outputs, and the hand-written GPU benchmark `benchmark_gpu.cu`. See `prototype/README.md`. |
| `scripts/run_gpu.sh` | Everything to run on a GPU machine, in order. |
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

On the GPU so far: correctness and one set of timings at SF 1, with the old
per-thread atomics. Not yet: timings with the block reduction, SF 10, and
`prototype/benchmark_gpu.cu`.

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
