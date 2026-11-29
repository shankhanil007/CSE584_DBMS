# packedjit

A query compiler that generates fused GPU kernels reading bit-packed columns
directly. Course project for CSE 584, Fall 2026. **Start with
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**: the complete, current briefing
(spec, status, results, next steps). [HANDOFF.md](HANDOFF.md) is the older
October plan.

**Status.** Everything except the GPU launch path runs and is tested on a
laptop without a GPU. `packedjit/gpu.py` and `scripts/greatlakes.sbatch` have
never been run: no NVIDIA GPU was available when they were written. No
performance result exists yet.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest                      # about 40 seconds; needs a C++ compiler (clang or gcc)
```

On a GPU machine, also install the CuPy wheel that matches its CUDA version,
for example `pip install cupy-cuda12x`.

## Use

```sh
packedjit prepare --sf 0.1 --out data/sf0.1     # generate TPC-H lineitem and encode it
packedjit info --data data/sf0.1                # widths, bases and sizes per column
packedjit query --data data/sf0.1 --tpch q6 --check
packedjit query --data data/sf0.1 --check --sql \
    "select l_shipmode, count(*) from lineitem where l_tax < 0.05 group by l_shipmode"
packedjit show-code --data data/sf0.1 --tpch q6 --level C --encoded --late
packedjit fuzz --data data/sf0.1 --count 50     # random queries against DuckDB
packedjit bench --data data/sf0.1 --out results.csv
```

`query`, `fuzz` and `bench` take `--backend`:

| Backend | What runs | Needs |
|---|---|---|
| `numpy` | A separate NumPy executor. Does not use the code generator. | nothing |
| `twin` (default) | The generated kernel source, compiled as ordinary C++ and run on the CPU. | a C++ compiler |
| `cuda` | The generated kernel source, compiled by NVRTC and run on the GPU. | CuPy and a GPU |

`--check` compares the answer with DuckDB on the same rows.

## What the generator can vary

| Flag | Meaning |
|---|---|
| `--level P` | Plain: uncompressed arrays. The baseline. |
| `--level A` | Width and base are read from metadata arrays while the kernel runs. `--layout uniform` or `chunked`. |
| `--level C` | Width and base are written into the kernel source as constants. |
| `--encoded` | Compare packed values with a pre-shifted constant, without adding the base back. Level C only. |
| `--late` | Unpack the filter columns first, and the rest only for rows that pass. |
| `--const-args` | Pass WHERE constants as kernel arguments, so one compiled kernel serves many constants. |

Level B (a `switch` over pre-built unpackers) is not implemented.

## How the code is organised

| File | Role |
|---|---|
| `bitpack.py` | Pack and unpack integers of 0 to 32 bits into 64-bit words. |
| `encoder.py` | Choose base and width, per column or per chunk. Dictionaries. |
| `catalog.py` | Encoded columns on disk: `catalog.json` plus `.npy` files. |
| `data.py` | Generate TPC-H with DuckDB and export `lineitem` as integers. |
| `sqlfront.py` | Parse SQL (sqlglot), bind to the catalog, fold constants, track decimal scale. |
| `codegen.py` | Generate the kernel source. |
| `twin.py` | Compile that source as C++ with a small CUDA shim and run it on the CPU. |
| `numpy_ref.py` | Independent reference executor. |
| `gpu.py` | CuPy runtime. **Untested.** |
| `result.py` | Turn raw accumulators into rows; compare rows with DuckDB. |
| `engine.py` | Run one query on a chosen backend. |
| `fuzz.py` | Random-query tester. |
| `bench.py` | Experiment matrix and CSV output. |
| `queries.py` | TPC-H queries 1 and 6. |

Everything is an integer inside the engine: dates are days since 1970-01-01,
decimals are scaled integers (`0.06` at scale 2 is `6`), and low-cardinality
strings are codes into a sorted dictionary.

## First run on a GPU

1. `packedjit fuzz --data <dir> --backend cuda --count 50`. This is the first
   time `gpu.py` executes, so expect to fix things in it. The kernel source
   itself is the same text the twin already tests.
2. `packedjit bench --data <dir> --backend cuda --out results.csv`.
3. On Great Lakes, fill in the account name in `scripts/greatlakes.sbatch` and
   check the partition and module names first.

## Known limits

- One table, no joins, no NULLs, no variable-length strings (`l_comment` is skipped).
- Values wider than 32 bits after subtracting the base are not supported.
- `GROUP BY` works on columns with a small value range (dictionary columns, flags, small integers).
- Sums are 64-bit. TPC-H query 1's `sum_charge` is expected to fit at scale factor 10 but has not been tried there.
- Timings from the `twin` backend come from a sequential CPU loop. They show the harness works and are not results.
