packedjit - README
==================

packedjit is a query compiler for analytical SQL on a GPU. It stores a table
bit-packed (frame of reference: each column keeps value minus a base, in the
fewest bits that hold every value), and for each SQL query it generates one
fused CUDA kernel that reads the packed columns directly: unpack, filter,
compute and aggregate in a single pass. An encoding-aware planner decides,
from catalog statistics only, the order of the filters, which filters are
tested together, packed comparisons, late unpacking and block skipping. Every
answer can be checked against DuckDB.

CSE 584, Fall 2026. Installation: see INSTALL.txt.


=============================================================================
SECTION 1. USAGE
=============================================================================

All commands below are run from the top folder, inside the virtual environment
(source .venv/bin/activate). Every command prints help with -h, for example
"packedjit query -h".


1.1 Data
--------

The tool works on the TPC-H "lineitem" table. "packedjit prepare" generates it
with DuckDB's TPC-H generator, encodes every column, and writes a folder
(catalog.json plus one array per column, and per-chunk min/max zone maps).
Small data for a first try: scale factor 0.01 (60,175 rows, about one second).

    packedjit prepare --sf 0.01 --out data/sf0.01
    packedjit prepare --sf 0.01 --out data/sf0.01_sorted   --order sorted:l_shipdate
    packedjit prepare --sf 0.01 --out data/sf0.01_shuffled --order shuffled

  --sf SF            TPC-H scale factor (0.01, 0.1, 1, 10, ...; SF 1 = 6 million rows)
  --out DIR          output folder
  --order ORDER      row order: tpch (default, as generated), sorted:<column>, shuffled[:seed]
  --chunk-shift N    log2 of rows per chunk for zone maps (default 10 = 1,024 rows)

Example queries (small text files) are in examples/:

    examples/q6.sql             TPC-H Q6 (three range filters, one SUM)
    examples/q1_simplified.sql  TPC-H Q1 style GROUP BY with COUNT, SUM, AVG
    examples/five_filters.sql   five range filters, COUNT and SUM
    examples/or_filter.sql      OR / NOT on dictionary-encoded strings, GROUP BY

TPC-H Q1 and Q6 are also built in (--tpch q1, --tpch q6).


1.2 Running a query
-------------------

    packedjit query --data data/sf0.01 --tpch q6 --check
    packedjit query --data data/sf0.01 --sql "$(cat examples/q6.sql)" --check
    packedjit query --data data/sf0.01_sorted --tpch q6 --check \
        --encoded --late --plan warp --merge --zone --split warp --count

The last line is the full planner (all five rules). --count makes the kernel
count how many values it unpacked per column. Output: "matches DuckDB" (with
--check) and the result rows.

Main options of "query" (the same options apply to show-code, fuzz and bench):

  --data DIR                  folder written by "prepare" (required)
  --tpch q1|q6 / --sql "..."  the query
  --backend numpy|twin|cuda   numpy: independent NumPy executor (no code generation);
                              twin (default): the generated kernel compiled as C++ on the CPU;
                              cuda: the generated kernel compiled by NVRTC and run on the GPU
  --check                     compare the answer with DuckDB on the same rows
  --level P|A|C               P: plain 32-bit columns; A: packed, width and base read at
                              run time; C (default): packed, width and base written into the kernel
  --plan off|sql|selectivity|rank|warp
                              rule R1: test range filters one at a time ("stages") in query
                              order, most selective first, cheapest per thread, or cheapest
                              per warp (from zone maps). off (default): one test for the WHERE
  --split each|warp           with --plan: each = one test per filter; warp = filters share one
                              test unless a separate test stops at least half of the warps
  --merge                     rule R2: lo <= x <= hi as one unsigned comparison
  --encoded                   rule R3: compare packed codes with pre-shifted constants (level C)
  --late                      rule R4: unpack non-filter columns only for rows that pass
  --zone                      rule R5: skip a 1,024-row chunk whose min/max cannot pass
  --narrow                    32-bit arithmetic where the catalog proves it cannot overflow
  --const-args                pass WHERE constants as kernel arguments (one kernel serves
                              many constants; used with the kernel cache)
  --reduce thread|warp|block  how per-thread totals are combined (default block)
  --acc switch|index          where GROUP BY totals live (default switch = registers)
  --count                     count unpacked values per column

Supported SQL: one table (lineitem); WHERE with comparisons, BETWEEN, IN, AND,
OR, NOT; SUM, COUNT(*), MIN, MAX, AVG over arithmetic expressions; GROUP BY on
small-domain columns (flags, dictionary strings); ORDER BY. Date and interval
arithmetic of the TPC-H form is folded. Not supported: joins, NULLs, long
strings (l_comment is not loaded). A query whose sum could overflow 64 bits is
refused, never answered wrongly.


1.3 Inspecting the compiler
---------------------------

    packedjit info      --data data/sf0.01                 # base, bit width, sizes per column
    packedjit plan      --data data/sf0.01_sorted --tpch q6 --zone
                        # planner's estimates, stage order, and exactly what each order reads
    packedjit show-code --data data/sf0.01 --tpch q6 --encoded --late --plan warp --merge
                        # prints the generated CUDA kernel
    packedjit variants  --data data/sf0.01                 # the 30 Q6 variants used in E1
    packedjit fuzz      --data data/sf0.01 --count 50      # random queries checked against DuckDB


1.4 Experiments
---------------

    packedjit bench --data DIR --suite SUITE [--variants] [--backend twin|cuda]
                    [--repeats N] [--out file.csv]

  planner   E1: rule-by-rule ablation over Q6 and its variants (use --variants)
  levels    plain vs packed, run-time metadata (A) vs constants in code (C)
  reduce    atomics per thread vs per warp vs per block
  cache     E3: a stream of Q6 queries with and without the kernel cache (--count N)
  duckdb    E2: DuckDB on the CPU, on its compressed file and in memory
  cudf      E2: cuDF on the GPU (if installed)
  sirius    E2: Sirius on the GPU (if available)
  endtoend  E2: packedjit end to end, SQL in, rows out

Timings from the twin backend come from a CPU emulation and are not results;
use --backend cuda on a GPU. --repeats sets the timed runs per configuration
(default 5; the scripts below use 25, as in our results).

Full GPU runs, as used for our results (GPU machine):

    scripts/run_gpu.sh 10       # tests, data in three row orders, correctness, all suites (SF 10)
    scripts/run_sirius.sh 10    # Sirius vs DuckDB vs packedjit, three row orders
    scripts/inspect_gpu.sh data/sf10_tpch results/inspect   # registers, SASS, Nsight (optional)

Each writes a folder under results/. To print every analysis table from one:

    packedjit report results/gpu-sf10-20261129-212553

results/ holds the CSV and text outputs of our runs on an RTX 5070 Ti Laptop
GPU (gpu-*: our engine and DuckDB; sirius-*: the Sirius comparison).


=============================================================================
SECTION 2. MAJOR FUNCTIONS AND WHERE TO FIND THEM
=============================================================================

The pipeline, in the order a query goes through it:

  prepare (once per table):  data.py -> encoder.py, bitpack.py -> catalog.py
  each query:                sqlfront.py -> planner.py -> codegen.py
                             -> gpu.py (GPU) or twin.py (CPU) -> result.py
                             (engine.py ties these together; cli.py is the command line)

2.1 Encoding and storage
  packedjit/bitpack.py    width_for, pack, unpack, unpack_at: pack integers of 0-32 bits
                          into 64-bit words and read them back.
  packedjit/encoder.py    choose_base_width (frame of reference), encode_uniform /
                          decode_uniform (one base per column), encode_chunked (one base
                          per chunk), build_dictionary (strings to sorted codes),
                          reduce_scale (decimals as scaled integers).
  packedjit/catalog.py    Column, Catalog: the encoded table on disk (catalog.json + .npy);
                          zone_map: min/max per 1,024-row chunk; build: write a catalog.
  packedjit/data.py       generate_tpch (DuckDB dbgen), export_table (to integers),
                          reorder (row orders), prepare (the "prepare" command).

2.2 SQL front end
  packedjit/sqlfront.py   bind: parse SQL with sqlglot and bind it to the catalog,
                          producing a BoundQuery (filters, aggregates, group keys, outputs);
                          constant folding of dates and intervals; check_overflow: refuse
                          queries whose sums could exceed 64 bits, using catalog min/max.

2.3 Encoding-aware planner (rules R1-R5)
  packedjit/planner.py    make_plan: build the plan (range stages, order, grouping, zone
                          checks) for a query.
                          estimate_selectivity, chunk_selectivity: pass rates from min/max
                          and zone maps.
                          warp_prob: chance that a warp of 32 rows still has a live row,
                          1 - (1 - p)^32.
                          thread_cost / warp_cost: expected bits read per row, per thread
                          and per warp.
                          WarpModel.best_order: search over filter orders for the cheapest.
                          group_stages and SPLIT_KEEP: test filters together unless a
                          separate test stops at least half of the warps.
                          order_stages: the orders sql / selectivity / rank / warp.
                          simulate: exact count of what a generated kernel reads, per
                          thread and per warp. describe: text used by "packedjit plan".

2.4 Code generation
  packedjit/codegen.py    Options: every generator setting (level, rules, reduction, ...).
                          generate: write the CUDA C++ source of one fused kernel for a
                          bound query and plan; returns a Kernel (source, parameters,
                          signature).
                          _specialized_reader / _narrow_reader: unpacking code with width
                          and base written in (level C).
                          _stage_fail: filter tests (merged unsigned tests, packed
                          constants). _zone_test: per-chunk block skip.
                          _reduction: warp shuffle + shared-memory block reduction, one
                          atomic per total per block.
                          host_args, data_bytes: kernel arguments and bytes read.

2.5 Running kernels
  packedjit/gpu.py        GpuRuntime: compile with NVRTC through CuPy, kernel cache keyed
                          by kernel signature (compile), upload columns, launch, time with
                          CUDA events (run); compile_seconds measures a fresh compile.
  packedjit/twin.py       twin_source, build, run: compile the same generated source as C++
                          with a small CUDA shim and run it on the CPU (used for tests and
                          on machines without a GPU).
  packedjit/numpy_ref.py  execute: an independent NumPy executor used as a reference.
  packedjit/result.py     init_raw, finalize: turn raw accumulators into result rows
                          (decimals, AVG, dictionary decoding); rows_match: compare with DuckDB.
  packedjit/engine.py     run_query, run_kernel: run a query on a chosen backend;
                          reference_rows: DuckDB's answer.

2.6 Experiments, baselines and checking
  packedjit/bench.py      run_matrix: the levels / planner / reduce suites over many
                          configurations (E1); run_cache, cache_stream, break_even_runs (E3);
                          write_csv, format_table.
  packedjit/baselines.py  run_duckdb (CPU, compressed file and in memory), run_frames (cuDF),
                          load_sirius / check_sirius / run_sirius (Sirius with the table
                          pinned on the GPU), run_endtoend (packedjit, SQL in, rows out) (E2).
  packedjit/variants.py   q6_variants: Q6 with 1-5 range filters at 1%-90% pass rate (E1).
  packedjit/fuzz.py       QueryGenerator, check_query, run: random queries in the supported
                          subset, each run in many configurations and checked against DuckDB.
  packedjit/report.py     the "packedjit report" command: every analysis table (correctness,
                          ablation, regret, R^2, levels, cache, E2) from a results folder.
  packedjit/queries.py    TPC-H Q1 and Q6.
  packedjit/cli.py        main and cmd_*: the command line.

2.7 Scripts, tools, tests and prototype
  scripts/run_gpu.sh        all GPU experiments, in order, into results/gpu-sf<SF>-<time>/.
  scripts/run_sirius.sh     the Sirius / DuckDB / packedjit comparison in three row orders.
  scripts/inspect_gpu.sh    registers, local memory and SASS of key kernels; Nsight Compute.
  scripts/greatlakes.sbatch Slurm job for run_gpu.sh on a cluster (untested).
  tools/ptx_stats.py        compile kernels to PTX with clang and count instructions.
  tools/cuda_stub/          minimal CUDA declarations so clang can type-check kernels.
  tests/                    332 tests: bit packing, catalog, SQL binding, planner (against an
                            independent warp count), kernels on the CPU twin against DuckDB,
                            the GPU runtime against a CuPy stand-in (tests/fake_cupy.py),
                            CUDA syntax, PTX, and the experiment tools.
  prototype/                the midterm planner prototype and hand-written GPU benchmark
                            (see prototype/README.md).
