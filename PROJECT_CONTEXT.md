# Project context: Encoding-aware GPU kernels for bit-packed columns

**Read this file first.** It is the single, complete briefing for anyone (a person or an AI assistant) picking up this project. It was written on 2026-11-29 (updated the same evening with the first GPU run, section 9.8; the second GPU run at SF 1 and SF 10, section 9.9; and the code changes made in response, with their evidence and predictions, section 9.10; the third GPU run that tested them, section 9.11; the Sirius comparison prepared on branch `sirius`, section 9.12; its first two attempts and the planner's overhead, sections 9.13 and 9.14; status in section 12) and supersedes [HANDOFF.md](HANDOFF.md), which is the older October 2026 plan and is kept for history. Where the two differ, this file wins.

Contents:

1. The project in brief
2. How the idea evolved (and what the current spec is)
3. The research question and the planner's five rules
4. Prior work, the gap, and what we may and may not claim
5. Scope, milestones, experiments and baselines
6. Repository map
7. Design of `packedjit` (the main code)
8. The midterm planner prototype (`prototype/`)
9. All results so far
10. Known problems, discrepancies and pitfalls
11. Environment and machines
12. Status by milestone
13. Next steps, in order
14. How to work on this project (conventions)
15. Open questions
16. Files outside the repository

---

## 1. The project in brief

- **Course:** CSE 584, Advanced Database Management Systems, University of Michigan, Fall 2026.
- **Team (3):** Adithyan Raja, Shankhanil Borthakur, Jaya Singh. The team is new to GPU programming and prefers plain explanations.
- **Title (current):** *Generating GPU kernels with an encoding-aware planner for bit-packed columns.*
- **Repository:** https://github.com/shankhanil007/CSE584_DBMS (branch `main`).
- **Midterm presentation:** given on 2026-11-05 (8 minutes plus 3 minutes of feedback). The deck is `DB_MidtermProjectProposal.pdf` (see section 16).
- **Final report deadline:** not recorded anywhere (the deck says "[date]"). Ask the team.

**One sentence:** build a query compiler that takes a SQL query and the encoding of each column, and generates one fused GPU kernel that reads bit-packed columns directly. An encoding-aware planner on the host decides filter order, compares values without unpacking them, and unpacks the other columns only for rows that pass.

**The problem, in three steps** (deck slide 2):

1. Compression shrinks a column. Plain INT32 is 4 values in 128 bits. Bit-packed with a base plus 7 bits per value, it is 28 bits. More rows stay resident in GPU memory.
2. Reading a packed value costs work: the kernel must shift, mask and add the base back, `v = base + ((w >> off) & mask)`. Done for every row and every column, this eats the bandwidth we saved.
3. How much it costs depends on choices: which filter is tested first, whether we can compare without unpacking, and which columns are unpacked only for rows that pass. Today these choices are made by hand.

**Why it matters** (deck slide 3, figures as quoted on the slide):

- GPU memory capacity is the main limit on GPU analytics. TPC-H Q19 at scale factor 300 needs 65.3 GiB of GPU memory with plain columns and 17.5 GiB compressed (3.7× less), against an 80 GiB A100. Q1 and Q17 at SF 300 fit only when compressed. (Huang et al., VLDB 2026. **Not checked against the paper by us**; see section 10.)
- Up to 2× faster SSB queries than uncompressed, with bit-packed columns decoded inside the kernel (Afroozeh et al., DaMoN 2024, FastLanes-GPU).
- Compressed-data optimizations are applied by hand, and the authors leave the optimizer as future work (Huang et al., VLDB 2026).

---

## 2. How the idea evolved (and what the current spec is)

| Date | Document | Main question |
|---|---|---|
| Early Oct 2026 | `DBMS Project Idea.pdf` (two-page original idea, outside the repo) | Generated GPU kernels over compressed columns. |
| 2026-10-08 | [HANDOFF.md](HANDOFF.md), [docs/Project_Idea_Recap.pdf](docs/Project_Idea_Recap.pdf) | Does writing bit width and base into the kernel as constants (level C) beat reading them from metadata at run time (level A) or choosing among pre-built unpackers (level B), and does it repay compile time? |
| Oct 2026 | Written proposal: `CSE 584 Project Proposal Generating GPU Kernels with an Encoding-Aware Planner for Bit-Packed Columns.pdf` | Three analyses: (1) specialization, (2) automatic choice of optimizations by a planner, (3) sorted vs. unsorted data. |
| 2026-11-05 | **Midterm deck** `DB_MidtermProjectProposal.pdf` | **Current spec.** The planner with five rules is the headline. Specialization is one study inside milestone M4. |

Why the focus moved: a VLDB 2026 paper on fused bitmap indexes found only 0.8% to 4.6% difference between a general kernel and query-specialized ones for filters, so "specialization wins" was a weak bet. Huang et al. (VLDB 2026) explicitly leave an encoding-aware optimizer as future work, which makes the planner a clearer gap. The specialization study is still in scope (M4, and the written proposal), but it is no longer the headline.

**Treat the midterm deck as the specification.** Sections 3 and 5 restate it in full.

---

## 3. The research question and the planner's five rules

**Research question (deck slide 9):** how much do encoding-aware choices save in a fused GPU kernel, and when do warps erase it?

A *warp* is a group of 32 GPU threads that execute together. If any one thread in a warp needs a column, the whole warp pays for reading it. So work skipped by a single thread may not save any time on a GPU.

**Architecture (deck slide 6):**

```
ONCE, ON THE CPU
  TPC-H data (lineitem via DuckDB) -> Encoder (FOR + bit-pack) -> Catalog (min, max, base, width)
                                          |  packed columns copied to GPU
EVERY QUERY                               v
  SQL (Q6-shaped) -> Planner (5 rules) -> Code generator (writes CUDA C++) -> NVRTC + cache (compile or reuse)
                       ^ catalog facts                                         | launch
                                                                               v
                                   GPU: one fused kernel: read packed -> filter -> unpack late -> sum
```

Every answer is checked against DuckDB (CPU). Speed is compared with Sirius (GPU) and with our own kernel on plain columns.

**The five rules (deck slide 7), shown on TPC-H Q6:**

| # | Rule | Meaning |
|---|---|---|
| ① | **Order** by warp-level cost from min/max | Test the filter that is cheapest and removes the most rows first. On Q6 the deck says shipdate first. |
| ② | **Merge** two bounds into one unsigned test | `lo <= x && x < hi` becomes `(unsigned)(x - lo) < span`: one comparison instead of two. |
| ③ | **Packed constants** | Translate each query constant into the packed domain at plan time (`bound - base`) and bake it into the code, so filters compare packed codes without adding the base back. |
| ④ | **Late unpack** | Unpack payload columns (for example price) only for rows that pass every filter. |
| ⑤ | **Skip** a whole block if its min/max can't pass | Per-block min/max statistics (zone maps) let a block of rows be skipped without reading it. |

Naive kernel against planned kernel (deck slide 7, pseudocode):

```
// Naive
d = unpack(shipdate, i); c = unpack(discount, i)
q = unpack(quantity, i); p = unpack(price, i)
if (d >= LO && d < HI && c >= .05 && c <= .07 && q < 24) sum += p * c

// Planned
cd = code(shipdate, i)
if (cd - LO_C >= SPAN_C) skip                // rules 1, 2, 3
cc = code(discount, i)
if (cc - DLO_C > DSPAN_C) skip
if (code(quantity, i) >= Q_C) skip
p = unpack(price, i)                         // rule 4: late
sum += p * (D_BASE + cc)
```

---

## 4. Prior work, the gap, and what we may and may not claim

### Three lines of work (deck slides 4 and 5)

| Line | Systems | Limitation |
|---|---|---|
| Query compilation on GPUs | Proteus, DogQC, Pyper, HeavyDB, CUDA Code-General (VLDB 2026 demo) | Fused per-query kernels, but on plain, uncompressed columns only. |
| Bit-packing on GPUs | GPU-FOR (SIGMOD 2022, open CUDA code), FastLanes-GPU (DaMoN 2024, research prototype, bit-packing only) | Kernels are hand-written per query. FastLanes-GPU shows four hand-written kernels for SSB Q1.1, Q2.1, Q3.1 and Q4.1. |
| SQL on compressed data | Fang et al. 2010; compressed TQP (Huang et al., VLDB 2026) | General SQL, but tuned by hand. Runs one operator at a time on PyTorch tensors. Its run-length encoding needs sorted data. No sub-byte bit-packing. Authors leave an encoding-aware optimizer and NULL handling as future work. |

Gap table (deck slide 5):

| System | Kernel generated per query | Bit-packed + FOR | One fused pass | Automatic filter/unpack plan | Unsorted data OK |
|---|---|---|---|---|---|
| CUDA Code-General '26 | Yes | No | Yes | No | n/a |
| GPU-FOR, FastLanes-GPU | No | Yes | Yes | No | Yes |
| Compressed TQP '26 | Partly | Partly | No | Manual | RLE: No |
| **Ours (planned)** | Yes | Yes | Yes | Yes | Yes |

"Ours" stays "planned" until the planner is merged into the generator and run on a GPU (sections 12 and 13).

### What we borrow and what we add

- **Borrowed:** operator fusion; query-time code generation with NVRTC; lightweight encodings (frame of reference, bit-packing, dictionary); decoding inside the query kernel; comparing encoded values without decoding (classic column stores, Abadi et al. 2006); late materialization; predicate ordering by selectivity and cost; zone maps; the evaluation method.
- **Added:** a generator that emits fused kernels over packed columns; a planner that chooses filter order, merged tests, packed constants, late unpacking and block skipping automatically from catalog facts; the measurement of when warps erase per-thread savings; a kernel cache with a measured break-even; the specialization study (constants in code against run-time metadata).

### Do not claim

- That decoding inside the kernel, GPU code generation, zone maps or predicate ordering are new in isolation. What is new is choosing them automatically inside generated kernels over packed data.
- That we beat existing packed-data systems. The VLDB 2026 TQP code is not public.
- That a speed-up over DuckDB (a CPU system) proves the idea.

### Classic references to cite for borrowed ideas (not on the deck's reading list yet)

- Predicate ordering by rank, (1 − selectivity) / cost: Hellerstein and Stonebraker, "Predicate Migration", SIGMOD 1993; Hellerstein, TODS 1998.
- Zone maps: Moerkotte, "Small Materialized Aggregates", VLDB 1998.

### Reading list (deck slide 11)

- Boffa et al. *Tile-Based Decompression in Compiled GPU Engines.* PVLDB 20(2), 2026.
- Huang et al. *GPU Acceleration of SQL Analytics on Compressed Data.* PVLDB 19(3), 2026 (arXiv 2506.10092). Pages 320–333.
- Yogatama et al. *Rethinking Analytical Processing in the GPU Era* (Sirius). CIDR 2026.
- Ozawa, Goda. *Data Path Fusion in GPU for Analytical Query Processing.* arXiv 2605.10511, 2026.
- Alwahibi et al. *Into the CUDA Multiverse of Runtime Compilation* (CUDA Code-General). PVLDB 19(12): 4658–4661, 2026.
- Shanbhag et al. *Tile-based Lightweight Integer Compression in GPU* (GPU-FOR). SIGMOD 2022.
- Afroozeh, Felius, Boncz. *Accelerating GPU Data Processing using FastLanes Compression.* DaMoN 2024.
- Hepkema et al. *G-ALP: Rethinking Light-weight Encodings for GPUs.* DaMoN 2025.
- Zhang et al. *Tile-Based Direct Query on Adaptively Compressed Data* (GTileQuery). IEEE TPDS 2026.
- Fang, He, Luo. *Database Compression on Graphics Processors.* PVLDB 3, 2010.
- Funke, Teubner. *Data-Parallel Query Processing on Non-Uniform Data.* PVLDB 13, 2020. (Thread divergence in compiled GPU queries; relevant to the warp question.)
- Paul et al. *Improving Execution Efficiency of JIT-Compilation-Based Query Processing on GPUs.* PVLDB 14, 2021. (Also relevant to the warp question.)
- Abadi, Madden, Ferreira. *Integrating Compression and Execution in Column-Oriented DBMSs.* SIGMOD 2006.
- Raasveldt, Mühleisen. *DuckDB: an Embeddable Analytical Database.* SIGMOD 2019.

Also noted in October: *Bridging the Indexing Gap in Fused GPU Query Engines* (PVLDB 19(10): 2853–2865; the 0.8%–4.6% general-against-specialized result), *ZipFlow* (PVLDB 19(12): 3888–3901; generates decompression kernels for data movement, the closest overlap to check), *Bespoke OLAP* (PVLDB 19(11): 3759–3771; background), the ADMS 2026 workshop paper *Automated Operator Fusion for GPU-Accelerated SQL*, the Crystal study (SIGMOD 2020), and *From Custom-Fit to Portable* (arXiv 2607.07632).

### Reference code repositories (study only, do not copy)

| Repository | Paper | Useful for |
|---|---|---|
| https://github.com/MaxEmanuel/CUDACodeGeneral | CUDA Multiverse demo | NVRTC usage (`codegen/jit_compiler.hpp`), operator `produce()` code generation, TPC-H query definitions |
| https://github.com/benbii/fusebmpidx | Fused bitmap index | Fused kernel style on SSB; includes a copy of Crystal |
| https://github.com/zipflow-artifact/vldb2026_zipflow | ZipFlow | Bit-packing kernels (`compressors/bitpack_kernels.py`, `compressors/bitpack_comp.py`) |

None of the three had a licence file when checked on 2026-10-08. Study them for design and write original code. The team asked that code references come only from VLDB papers.

---

## 5. Scope, milestones, experiments and baselines

### Scope (deck slide 9)

- **In scope:** the TPC-H `lineitem` table; SUM with range filters; FOR + bit-packing per block; dates as integer days, decimals as scaled integers.
- **Out of the core:** joins, GROUP BY, dictionary and RLE kernels. (The code already supports GROUP BY on small domains and dictionary columns; they are simply not part of the core experiments.)
- Also out of scope since October: sorting on the GPU, variable-length strings, NULLs, subqueries.

### Milestones (deck slide 9)

| ID | Milestone | Done when |
|---|---|---|
| M0 | Encoder + catalog | lineitem compression ratio known |
| M1 | Hand-written CUDA Q6, packed and plain | matches DuckDB |
| M2 | Generator emits the M1 kernel for any Q6-shaped query | |
| M3 | Planner: 5 rules with on/off flags, plus an unpack counter | ablation table |
| M4 | Baselines DuckDB and Sirius; NVRTC + cache; specialization study | |
| Stretch | Skewed or stale statistics, warp vote, dictionary, sorted vs. shuffled size | |

Planned weeks after the midterm: week 1 M0–M1, week 2 M2, week 3 M3, week 4 M4, week 5 analysis and report.

### Experiments (deck slide 10)

| # | Question | Experiment | Analysis |
|---|---|---|---|
| E1 | Does the planner help? | Q6 and variants: 1–5 filters, 1%–90% pass rate; each rule on/off; TPC-H row order and sorted | Kernel time; bits read per row and per warp |
| E2 | Packed vs. existing systems? | Our kernel packed and plain vs. Sirius vs. DuckDB | Query time; GPU memory |
| E3 | Does caching compiled kernels pay off? | Repeated queries, with and without the kernel cache | Compile time saved; cache hits; total time |

The written proposal adds: TPC-H scale factors 1 and 10; planner-chosen settings compared with no optimizations and with hand-tuned settings; bits per row for bit-packing against run-length encoding on sorted and shuffled data, plus kernel time on both; GPU memory, packed against plain; the specialization study (constants in code against metadata at run time, compile time, break-even number of runs, cache reuse). Timing: 5 warm-up runs, 25 timed runs, report the median.

### Baselines

- **DuckDB (CPU):** checks every answer and gives a CPU speed baseline.
- **Sirius (GPU, CIDR 2026):** in-memory path, narrowest integer types, planning time excluded. Not set up yet. If it cannot be installed on the available GPU, fall back to cuDF (the October plan).
- **Our own kernel on plain columns (level P):** isolates the effect of packing and planning.

### Metrics proposed for the midterm (from the Gemini chat; useful definitions)

- **Unpacked value ratio:** values unpacked by the planned kernel divided by values unpacked by eager unpacking (K columns × N rows).
- **Warp-level unpack rate:** the probability that a warp reads column k is 1 − (1 − p)^32, where p is the fraction of rows still alive before column k. This model matches our measurement (section 9).
- **Planner regret:** time of the planner-chosen plan minus time of the best hand-tuned plan, on uniform, skewed and stale-statistics data.
- **Break-even runs:** ⌈T_compile / (T_run_metadata − T_run_constants)⌉.

---

## 6. Repository map

```
CSE584_DBMS/
  PROJECT_CONTEXT.md        this file (read first)
  HANDOFF.md                October 2026 plan and status (history; superseded here)
  README.md                 setup and command-line usage
  pyproject.toml            package "packedjit"; deps numpy, duckdb, sqlglot; dev: pytest
  .gitignore                .venv, __pycache__, *.egg-info, .pytest_cache, /data/, /results/, .DS_Store, *.bin
  results/gpu-sf1-20261129-165025/   first GPU run (SF 1, RTX 5070 Ti Laptop, old per-thread atomics), force-added; section 9.8
  results/gpu-sf1-20261129-174603/   second GPU run, SF 1, block reduction (commit 534eb02); section 9.9
  results/gpu-sf10-20261129-175603/  second GPU run, SF 10, block reduction (commit c92312d); section 9.9, the numbers to trust
  NEXT_STEPS.md             what to do next on the GPU machine
  docs/Project_Idea_Recap.pdf   one-page October summary of the idea (A/B/C framing)
  packedjit/                the query compiler and planner (the main system)
  tests/                    pytest suite (314 tests pass, about 3 minutes)
  prototype/                midterm planner prototype, its outputs, and benchmark_gpu.cu (was cse584_initial_results/)
  scripts/run_gpu.sh        everything to run on a GPU machine, in order
  scripts/inspect_gpu.sh    GPU machine: SASS, registers, local memory, Nsight Compute for key kernels
  scripts/greatlakes.sbatch Slurm job that runs run_gpu.sh on Great Lakes (UNTESTED)
  tools/cuda_stub/          minimal CUDA declarations so clang can type-check CUDA without the SDK
  tools/ptx_stats.py        compile kernels to PTX with clang's NVPTX back end; count instructions, 64-bit ops, local memory
```

Branches: `main` holds the state before the 2026-11-29 refactor; all work since then is on the `shankhanil` branch.

### `packedjit/` file by file

| File | Role |
|---|---|
| `bitpack.py` | Pack and unpack integers of 0 to 32 bits into 64-bit words (NumPy). |
| `encoder.py` | Choose base (minimum) and bit width per column or per chunk; build sorted dictionaries for low-cardinality strings. |
| `catalog.py` | Encoded columns on disk: `catalog.json` plus `.npy` files. Per-column min and max; per-chunk min/max (zone maps, `<col>.zone.npy`, computed on first use for older catalogs); the row order. `DEFAULT_CHUNK_SHIFT = 10` (1024 rows per chunk). |
| `data.py` | Generate TPC-H with DuckDB (`CALL dbgen(sf=...)`), export `lineitem` as integers (`l_comment` is skipped), and apply a row order: `tpch`, `sorted:<column>` (stable) or `shuffled[:seed]` (default seed 42). DuckDB's copy keeps TPC-H order. |
| `sqlfront.py` | Parse SQL with sqlglot, bind to the catalog, fold constants, track decimal scale. Refuses (`OverflowRisk`) any query whose arithmetic or SUM could exceed 64 bits on the loaded data, bounded from catalog min/max. |
| `planner.py` | The encoding-aware planner (section 7). `make_plan` turns the WHERE clause into ordered range stages plus a residual, and (`split="warp"`) groups consecutive stages into one test unless a separate test drops at least half the warps (`warp_reach`, `group_stages`, `SPLIT_KEEP = 0.5`); `simulate` counts exactly what a kernel reads, per thread and per warp; `describe` prints a plan. |
| `codegen.py` | Generate the kernel source. `LEVELS = ("P", "A", "C")`, `PLANS = ("off", "sql", "selectivity", "rank", "warp")`. `Options` holds level, encoded predicates, late unpacking, const-args, `local_limit = 64`, plan, merge_ranges, zone_skip, count_unpacks, `reduce` (`thread`, `warp` or `block`, default `block`; section 7, kernel structure), and since the second GPU run `split` (`each`/`warp`), `narrow` (32-bit arithmetic), `acc` (`switch`/`index`, GROUP BY totals) and `zone_check` (`chunk`/`row`). `Kernel.signature` hashes the code without comment lines (the cache key). |
| `twin.py` | Compile the generated CUDA source as ordinary C++ (clang/gcc) through a shim that defines `__global__`, `blockIdx`, `threadIdx`, `gridDim`, `blockDim`, `__shared__`, the atomics, `__syncthreads` and `__shfl_down_sync`, and run it through `ctypes`. Kernels whose threads never wait for each other run one thread after another; kernels with a warp or block reduction run one block at a time with one OS thread (pthread) per CUDA thread and real barriers, so the shuffles and shared memory execute as written. `compile_seconds` times a fresh compile. `blockIdx` and `threadIdx` are hidden kernel parameters, not thread-locals: on macOS each loaded library with thread-locals takes one of 512 pthread keys, and the full test suite loads more kernels than that (it aborted at the 500-600th, found 2026-11-29). Tests the generated code without a GPU. |
| `numpy_ref.py` | Independent reference executor that does not use the code generator. |
| `gpu.py` | CuPy runtime: NVRTC compile, in-memory cache keyed by `Kernel.signature`, device transfer (cached per catalog and layout), launch, CUDA-event timing, unpack counters. Block size 256 (must be a multiple of 32), grid at most 4096, NVRTC option `--std=c++14`. `compile_seconds()` adds a unique comment to force a fresh compile. Tested against `tests/fake_cupy.py`, and **ran on a real GPU on 2026-11-29** (RTX 5070 Ti Laptop, CuPy 14.2): every answer matched DuckDB (section 9.8). |
| `result.py` | Turn raw accumulators into result rows; compare rows with DuckDB. |
| `engine.py` | `run_query` (SQL in, rows out) and `run_kernel` (a generated kernel on `twin` or `cuda`, with optional counters). |
| `fuzz.py` | Random-query tester: each random query runs on 20 configurations (10 from October, 5 planner configurations, and 5 added after the second GPU run: grouped tests, 32-bit, group totals indexed by group, the per-row zone check) and is compared with DuckDB. Queries refused for overflow are skipped and redrawn. |
| `variants.py` | Q6 variants for E1: 1–5 range filters over shipdate, discount, quantity, tax and partkey, target pass rates 1%–90%, ranges cut from data quantiles, reproducible by seed. |
| `bench.py` | Suites `levels`, `planner` (E1), `reduce` (one atomic per thread, warp or block; added after the first GPU run), `cache` (E3), and `duckdb` and `cudf` (E2). Matrix records carry exact unpack counts from `planner.simulate` and `reduce`, `split`, `narrow`, `acc` and `tests` (number of tests) columns. GPU timing: 5 warm-up launches, then the timed repeats (the proposal's method). |
| `baselines.py` | E2. `run_duckdb`: DuckDB on an in-memory copy of its own table, all CPU threads. `run_frames`: the query as DataFrame operations (filter mask, 64-bit arithmetic, sum or groupby) on the plain integer columns level P reads; with cuDF on the GPU, with pandas in tests. Sirius is not wrapped (it must be built against libcudf). |
| `report.py` | `packedjit report FOLDER`: every table of section 9.9 from the CSVs (correctness, clocks, reduction, ablation, regret, R², levels and break-even, cache, E2), using medians. On the SF 10 folder it reproduces section 9.9's numbers. |
| `queries.py` | TPC-H Q6 and Q1 in standard SQL. |
| `cli.py` | Command line `packedjit` with subcommands `prepare`, `info`, `query`, `show-code`, `plan`, `variants`, `fuzz`, `bench`, `report`. |

### Tests

| File | Covers |
|---|---|
| `test_bitpack.py`, `test_catalog.py`, `test_sqlfront.py` | Packing at every width, catalog layouts, zone maps, row orders, SQL binding, the overflow guard. |
| `test_kernels.py` | Every level and October flag on the twin against DuckDB; synthetic awkward encodings; every reduction (thread, warp, block) at several grid and block sizes for Q1, Q6 and a MIN/MAX GROUP BY; the shared-memory fallback from block to warp. |
| `test_planner.py` | Plans, orders, residuals, catalog-proven filters, staged code shape, merged tests, zone checks, const-args shape stability, planned kernels vs DuckDB at every level and order, kernel counters = simulation, simulation = the midterm prototype's method, sorted-data savings. |
| `test_gpu_runtime.py` | `gpu.py` against `fake_cupy.py`: Q1/Q6 answers, counters across repeats, device caching, scalar sizes, bench suites on the `cuda` backend. |
| `test_cuda_syntax.py` | Generated kernels and `prototype/benchmark_gpu.cu` type-check as CUDA with clang (skipped if clang lacks CUDA support). |
| `test_tools.py` | Fuzzer, all bench suites, Q6 variants, the CLI, the E2 baselines (DuckDB, and pandas standing in for cuDF, on Q1/Q6/variants and 25 random queries), `packedjit report` on a folder of twin results. |
| `test_ptx.py` | With an NVPTX clang (Homebrew `llvm`): Q1's group totals have no local memory with `acc=switch` (288 bytes with `index`), and `--narrow` needs under 60% of the 64-bit instructions per row. Skipped without one. |

Planner tests also cover grouped tests (`split`), the chunk loop at several launch sizes with counters equal to the simulation, and the old per-row zone check; kernel tests cover `--narrow` at every level (synthetic widths 0 and 32, negative bases, constants outside the packed range) and both `acc` modes with every reduction.

314 tests, all passing on the Mac on 2026-11-29 (275 before the changes of section 9.10; on the GPU laptop in the second run: 257 passed and 18 skipped, the skipped ones being the clang CUDA checks). Fixtures: TPC-H SF 0.01 with 256-row chunks, in TPC-H order and sorted by `l_shipdate`. A C++ compiler is needed for the twin.

### Command line

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest

packedjit prepare --sf 0.1 --out data/sf0.1 [--order tpch|sorted:l_shipdate|shuffled] [--chunk-shift N]
packedjit info --data data/sf0.1
packedjit plan --data data/sf0.1 --tpch q6 [--zone] [--eager] [--order warp] [--level C]
packedjit query --data data/sf0.1 --tpch q6 --check --encoded --late --plan warp --merge --zone --count
packedjit show-code --data data/sf0.1 --tpch q6 --encoded --late --plan warp --merge
packedjit variants --data data/sf0.1
packedjit fuzz --data data/sf0.1 --count 50 [--seed N] [--backend twin|numpy|cuda]
packedjit bench --data data/sf0.1 --suite levels|planner|reduce|cache [--variants] [--count 20] \
    [--backend twin|cuda] [--queries q6 q1] [--repeats 5] [--out file.csv]
```

`query` and `show-code` take `--tpch {q1,q6}` or `--sql`, `--level {P,A,C}` (default C), `--encoded`, `--late`, `--const-args`, `--layout {uniform,chunked}` (level A only), `--plan {off,sql,selectivity,rank,warp}`, `--merge`, `--zone`, `--reduce {thread,warp,block}`. `query` also takes `--backend`, `--check` (compare with DuckDB) and `--count` (print per-column unpack counts from the kernel). `plan` prints the chosen plan, estimated vs. actual pass rate per stage, and the exact per-thread and per-warp reads of every order.

---

## 7. Design of `packedjit`

### Data representation

- Dates are days since 1970-01-01. 1994-01-01 = 8766, 1995-01-01 = 9131.
- Decimals are scaled integers: `DECIMAL(15,2)` is stored in cents with scale 2, so `0.06` becomes `6`. Columns whose values are all whole are stored at a lower scale (`l_quantity` at scale 0, 6 bits).
- Low-cardinality strings (`l_returnflag`, `l_linestatus`, `l_shipmode`, ...) become codes into a **sorted** dictionary, so code order matches value order.
- Every expression carries a decimal scale. Multiplication adds scales. Addition and comparison align scales first. `1 - l_discount` becomes `100 - discount` at scale 2.
- Aggregates accumulate in 64-bit integers. `AVG` is `SUM / COUNT` computed on the host. Integers throughout, because parallel floating-point sums depend on order.

### Packed format

- Values are stored as `value - base` (frame of reference) and packed least-significant-bit first into 64-bit words. Value `i` at width `w` starts at bit `i * w`.
- One padding word at the end of each buffer, so a two-word read is always safe.
- Widths are 0 to 32 bits. Width 0 means a constant column. Values wider than 32 bits after subtracting the base are not supported.
- Branch-free unpack that avoids a shift by 64:

```cpp
unsigned long long bit = (unsigned long long)i * W;
unsigned long long word = bit >> 6, sh = bit & 63;
unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
v &= MASK;   // MASK = (1ull << W) - 1
```

- Level C emits a one-word read when the width divides 64 (1, 2, 4, 8, 16, 32), since such values never cross a word boundary.
- **Two layouts:**
  - **Uniform:** one width and base for the whole column. Level C needs it; level A can read it too, so A and C read identical bytes.
  - **Chunked:** each chunk (default 1024 rows) has its own width, base and word offset (24 bytes of metadata per chunk). Level A only.

### Code generation levels and options

| Option | Meaning |
|---|---|
| `--level P` | Plain: the same generated kernel over uncompressed arrays. The baseline. |
| `--level A` | Width and base read from metadata arrays while the kernel runs (tile-based style). Uses generated chunk metadata even for the uniform layout. |
| `--level C` | Width and base written into the kernel source as constants (this project's specialization). |
| Level B | A `switch` over pre-built unpackers per width (FastLanes style). **Not implemented.** Stretch goal. |
| `--encoded` | Compare packed values with a pre-shifted constant, without adding the base back (`delta >= const - base`). Level C only. This is planner rule ③. |
| `--late` | Unpack the filter columns first, the rest only for rows that pass. This is rule ④. |
| `--const-args` | Pass WHERE constants as kernel arguments so one compiled kernel serves many constants (for the cache experiment). |
| `--plan ORDER` | Planner stages (rule ①); see below. |
| `--merge` | One unsigned test per two-sided range (rule ②). Needs `--plan`. |
| `--zone` | Block skip by zone maps (rule ⑤). Needs `--plan`. |
| `--count` | Per-column unpack counters written to an extra `cnt` output. |
| `--reduce R` | How per-thread totals reach the result: `thread` (an atomic per thread, the behaviour of the first GPU run), `warp` (warp shuffles, then one atomic per warp) or `block` (then shared memory, one atomic per block; the default). |
| `--split each\|warp` | Which planner stages share one test. `each` (default): one test per stage, as in both GPU runs. `warp`: a new test only where at most half of the warps that reached the current test still reach the stage (section 9.10). A shared test reads its columns first and combines conditions with `\|`, not `\|\|`. |
| `--zone-check chunk\|row` | With `--zone`: `chunk` (default) loops over chunks, each block taking whole chunks, and tests the zone map once per chunk; `row` is the grid-stride loop of both GPU runs, which tests on every row. |
| `--narrow` | 32-bit row index; at level C also 32-bit packed reads (two 32-bit words and a funnel shift) and 32-bit packed comparisons. Sums stay 64-bit. Used only when the catalog shows rows × width < 2^32 and rows < 2^31 − 2^23; otherwise the kernel stays 64-bit and says so in a comment. |
| `--acc switch\|index` | GROUP BY totals: `switch` (default) on the group number, so every index into the totals array is a constant and the totals can stay in registers; `index` is the array indexed by the group number (both GPU runs), which lives in local memory. |

### The planner (`planner.py`), added 2026-11-29

1. **Stages.** The WHERE clause is split into conjuncts. Each `column <op> constant` (op `<`, `<=`, `>`, `>=`, `=`; BETWEEN becomes two of these) is a range on one column; ranges on the same column are intersected into one stage `[lo, hi]` on logical values. Everything else (OR, NOT, `<>`, IN, column-to-column, arithmetic) stays in a **residual**, tested after the stages.
2. **Catalog clipping.** A bound every value already satisfies (by column min/max) is dropped; a stage that every value satisfies is dropped (`always_true`); a stage no value can satisfy marks the plan `never` (the kernel skips every row). Clipping is off with `--const-args`, so the kernel's shape depends only on the query's shape.
3. **Cost.** Reading a column costs its bit width per row (32 or 64 for level P; mean chunk width for level A chunked). Selectivity is estimated from min/max assuming a uniform spread.
4. **Orders.** `sql`: query order. `selectivity`: most selective first (the midterm prototype). `rank`: ascending `bits / (1 − selectivity)`, which minimises expected bits per thread for independent filters (Hellerstein). `warp`: tries every permutation (up to 7 stages, else rank) and picks the lowest expected bits per row *per warp*, estimated chunk by chunk: per-chunk selectivity from that chunk's zone map, and a warp reads a column with probability `1 − (1 − p)^32` where `p` is the chance a row is still alive. On shuffled data this reduces to the global model; on sorted data it sees whole chunks that cannot pass.
5. **Block skip.** With `--zone`, the kernel checks, per row, the zone maps of the stages whose zone map rules out at least one chunk (none on TPC-H order for Q6; ship date on data sorted by ship date). Warps cover 32 consecutive rows inside one chunk, so the check is uniform across a warp.
6. **Generated code.** For each stage: unpack the column (packed code at level C with `--encoded`, else the value), then `if (fail) continue;`. Merged form: `if ((unsigned long long)(r_x - LO) > SPANull) continue;`. With const args the span is checked for being negative first. Residual columns are unpacked after the stages, payload columns last (with `--late`) or before the stages (without).
7. **`simulate`** walks the same schedule over the real data and returns per-column values read per thread and 32-row groups that read each column (per warp). It equals the kernel's own counters exactly (tested), and in the generated grid-stride loop (block size a multiple of 32) a warp is always 32 consecutive rows from a multiple of 32, so the per-warp count is what the GPU does, unless the CUDA compiler moves loads across branches (only a GPU profile can show that).

### Kernel structure

- One fused kernel per query (`extern "C"`, found by name): unpack, filter, aggregate in one loop.
- Grid-stride loop over rows. With `--zone` (and the default `zone_check="chunk"`, since the second GPU run) a chunk loop instead: block b takes chunks b, b + grid, ..., tests each chunk's zone map once, and its threads stride over the chunk's rows; warps still cover 32 aligned consecutive rows, so `simulate` stays exact. Each thread keeps private accumulators (registers, or local memory if indexed by a run-time value).
- **Combining the totals (`--reduce`, changed after the first GPU run).** With `thread`, every thread that saw a passing row adds its totals to the result with `atomicAdd` on `unsigned long long`. All threads hit the same few addresses, and the GPU performs atomics on one address one at a time, so with 4096 × 256 threads this step dominated the first GPU run (section 9.8). With `warp`, the 32 threads of a warp first combine their totals in five `__shfl_down_sync` steps and lane 0 issues the atomics (32× fewer). With `block` (default), lane 0 of each warp then writes its totals to `__shared__` memory, `__syncthreads()`, and thread 0 folds the warps together and issues one atomic per slot per block (256× fewer at block size 256). This is the standard pattern for GPU aggregation (for example Crystal's block-wide reductions, Shanbhag et al., SIGMOD 2020). The per-warp totals need `32 × groups × aggregates × 8` bytes of shared memory; above 48 KiB the generator falls back to `warp`. Both need every thread to reach the end of the kernel (the loop uses `continue`, never `return`) and a block size that is a multiple of 32 (`gpu.py` enforces it).
- GROUP BY: each thread keeps a private array (groups × aggregates) when it has at most 64 entries, and falls back to per-row atomics for more. Since the second GPU run a row reaches its group's totals through a `switch` on the group number (constant indices, registers); the loops over the totals carry `#pragma unroll`. A per-group count records which groups exist. Group id is a dense index computed from the codes. Group value ranges (minimum and count per GROUP BY column) are written into the source at every level, including A, so a level A kernel is not fully independent of the data.
- ORDER BY is applied on the host to the small result.

Without `--plan` (the default, and the October behavior), the generator unpacks *all* filter columns first and tests the whole predicate as one `&&` expression; with `--plan` it tests one stage at a time (above). The generated text without `--plan` is unchanged from October.

### Supported SQL subset

One table. WHERE with comparisons, BETWEEN, IN, joined by AND, OR, NOT. Aggregates SUM, COUNT(*), MIN, MAX, AVG over arithmetic expressions. GROUP BY on dictionary or other small-domain columns. ORDER BY on the host. Constant folding for TPC-H forms such as `date '1994-01-01' + interval '1' year`, `date '1998-12-01' - interval '90' day`, `0.06 - 0.01`.

TPC-H Q6 as stored in `queries.py`:

```sql
select sum(l_extendedprice * l_discount) as revenue
from lineitem
where l_shipdate >= date '1994-01-01'
  and l_shipdate < date '1994-01-01' + interval '1' year
  and l_discount between 0.06 - 0.01 and 0.06 + 0.01
  and l_quantity < 24
```

The Q6 result is at scale 4 (cents × hundredths).

### Three test backends

1. **NumPy reference** (independent of the code generator).
2. **CPU twin** (compiles the exact generated source as C++; tests the generated code itself).
3. **CUDA** (CuPy + NVRTC on a real GPU; tested against `tests/fake_cupy.py`, and run on an RTX 5070 Ti Laptop GPU on 2026-11-29). The stand-in runs a cooperative kernel with at most two blocks, which does not change the answer (the grid-stride loop makes it independent of the grid size; tested).

Every result is checked against DuckDB. Q6 and Q1 match DuckDB at every level, flag and planner combination at scale factor 0.01 (tests) and 1 (by hand, 2026-11-29), in TPC-H, sorted and shuffled row order. Random queries at SF 1 (24 queries × 15 configurations) also match. **On the GPU (2026-11-29, SF 1):** Q6, Q1, 50 random queries × 15 configurations, and all 1,116 planner-suite runs matched DuckDB, and the kernel's unpack counters equalled the planner's simulation.

---

## 8. The midterm planner prototype (`prototype/`)

Written around 2026-11-03 for the midterm, with help from a Gemini chat. It is standalone and does not use `packedjit`; its planner logic now lives, extended, in `packedjit/planner.py`. Kept as the midterm record and as an independent check. See `prototype/README.md`.

| File | Role |
|---|---|
| `planner_and_packer.py` | Generates TPC-H SF 1 with DuckDB, extracts 4 Q6 columns as integers, **sorts all rows by `l_shipdate`**, builds a catalog (min, max, base, bit width), runs `EncodingAwarePlanner` on Q6, counts unpacked values, compares bit-packing with run-length encoding on sorted and shuffled rows, writes `.bin` column files (plain, packed, shuffled-packed; git-ignored) and `generated_q6_constants.cuh`. |
| `verify_prototype.py` | Checks the outputs: (A) Q6 revenue equals DuckDB's own SQL answer; (B) every packed `.bin` decodes back to the original; (C) thread-level vs. warp-level unpack work, sorted vs. shuffled. Run it after `planner_and_packer.py` in the same folder. |
| `generated_q6_constants.cuh` | Constants for the CUDA benchmark: row count, expected revenue, and per column bit width, base and encoded bounds. |
| `output_planner.txt`, `output_verify.txt` | The recorded console output of the two scripts. **These are the trustworthy midterm numbers.** |
| `benchmark_gpu.cu` | The hand-written GPU benchmark from deck slide 8 (source recovered from the Gemini chat on 2026-11-29), extended the same day (see below). |

How the prototype planner works:

- `RangePredicate(col, lower_incl, upper_incl)`. Q6 becomes shipdate [8766, 99999] and [0, 9130], discount [5, 7], quantity [1, 23].
- **Merge:** two ranges on the same column are intersected into one `[lo, hi]` range (shipdate becomes [8766, 9130]). This is still two comparisons; it is not rule ②'s single unsigned test.
- **Estimate selectivity** from min/max, assuming a uniform spread: overlap / (max − min + 1).
- **Encoded bounds:** `lo - base`, `hi - base`, clipped to [0, 2^width − 1] (rule ③).
- **Order:** sort filters by estimated selectivity, ascending (rule ①, but selectivity only, no cost).
- **Lazy payloads:** payload columns that are not filter columns are unpacked only after all filters (rule ④).

**`benchmark_gpu.cu`.** Build and run from `prototype/` after the two Python scripts: `nvcc -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu && ./benchmark_gpu` (`scripts/run_gpu.sh` does this). Seven kernels: (1) plain int32; (2) naive packed, widths at run time; (3) naive packed, widths as compile-time constants; (4) staged reverse order quantity > discount > shipdate; (5) staged selectivity order, run-time widths; (6) staged cost order discount > quantity > shipdate; (7) staged selectivity order, constants. Kernels 2–7 run on sorted and on shuffled rows. Comparisons: 2 vs 3 and 5 vs 7 isolate specialization; 5 vs 6 tests per-thread vs per-warp ordering. It then counts the warps that read `l_extendedprice` on both row orders (prediction: 15.0% sorted, 45.8% shuffled). Changes on 2026-11-29: the warp vote no longer runs inside timed launches (it biased kernel 7); 64-bit thread index; launch errors checked; kernels 3 and 6 added; both row orders. It type-checks as CUDA with clang on the Mac (host and device). **In the first GPU run (2026-11-29) it printed nothing:** `prototype_benchmark.txt` stops after the two Python scripts, so either `nvcc` failed (the laptop's `nvcc` was CUDA 12.4) or the program crashed, and the runbook did not keep error messages then. `run_gpu.sh` now saves them (`2>&1`). **In the second GPU run (SF 1 and SF 10, 2026-11-29) it still did not build**, now for a different reason: CUDA 12.8 was installed (`/usr/local/cuda-12.8`), but the laptop's host compiler is GCC 15, whose C++ and glibc headers CUDA 12.8 does not accept (34 errors, for example `__is_pointer` and `__builtin_operator_new` undefined, `noexcept` mismatches on `sinpif` and `rsqrtf`). Both the native and the `compute_90` attempt failed. Likely fix (not yet tried): `sudo apt install g++-14` and build with `nvcc -ccbin g++-14 ...`; GCC 14 is believed to be the newest host compiler CUDA 12.8 supports (**unverified**). The two Python scripts did run and reproduced the midterm tables (thread vs. warp work: sorted 1.45 values per row per warp and 14.9% of warps reading price; shuffled 3.19 and 45.9%).

---

## 9. All results so far

Every number here is labeled **measured** (from a recorded output) or **derived** (calculated from measured numbers). Sections 9.1–9.6 are the midterm numbers; 9.7 is from `packedjit` on the CPU on 2026-11-29 and reproduces them; **9.8 is the first GPU run** (same day, dominated by the old atomics); **9.9 is the second GPU run (SF 1 and SF 10, block reduction)**; 9.10 the changes made in response, with predictions; **9.11 the third GPU run, which holds the current GPU results.**

### 9.1 Catalog and compression, TPC-H SF 1, 6,001,215 rows (measured, `output_planner.txt`)

| Column | min | max | base | bit width |
|---|---|---|---|---|
| l_shipdate | 8036 | 10561 | 8036 | 12 |
| l_discount | 0 | 10 | 0 | 4 |
| l_quantity | 1 | 50 | 1 | 6 |
| l_extendedprice | 90100 | 10494950 | 90100 | 24 |

Plain: 128 bits/row (91.57 MB). Packed: 46 bits/row (32.91 MB). **2.78× smaller.** (Sizes in MiB; the Gemini chat quotes 96.0/34.5, which is in 10^6 bytes.)

Meaning: the four Q6 columns take about a third of the GPU memory when packed, regardless of row order.

### 9.2 All 15 exported lineitem columns at SF 0.1 (measured with `packedjit`, October)

34.4 MiB plain, 9.3 MiB uniform (3.7× smaller), 8.8 MiB chunked. With 1024-row chunks, the chunked layout is smaller than uniform only for `l_orderkey` (which is sorted). Every other column gets slightly larger because of 24 bytes of metadata per chunk.

### 9.3 Planner on Q6 (measured, `output_planner.txt`)

| Stage | Column | Estimated pass | Actual pass | Encoded bounds | Rows tested | Rows passed |
|---|---|---|---|---|---|---|
| 1 | l_shipdate | 14.45% | 15.15% | [730, 1094] | 6,001,215 | 909,455 |
| 2 | l_discount | 27.27% | 27.29% | [5, 7] | 909,455 | 248,078 |
| 3 | l_quantity | 46.00% | 45.97% | [0, 22] | 248,078 | 114,160 |

114,160 rows (1.90%) pass all filters. Values unpacked:

| Strategy | Values unpacked | Per row |
|---|---|---|
| Naive eager | 24,004,860 | 4.00 |
| Reverse order (quantity → discount → shipdate) | 9,626,446 | 1.60 |
| Planner order (shipdate → discount → quantity) | 7,272,908 | 1.21 (69.7% fewer than naive) |

Ground-truth revenue: 1231410782283 at scale 4 = **123141078.2283**.

Meaning: min/max summaries predict pass rates within 0.7 percentage points on TPC-H, because TPC-H values are spread evenly. Testing filters one at a time and unpacking price late saves about 70% of per-thread unpacking.

### 9.4 Correctness and warp-level work (measured, `output_verify.txt`)

- DuckDB Q6 revenue 123141078.2283 = our revenue. **PASS.**
- All four packed columns decode back to the plain values. **PASS.**

Thread vs. warp work, planner order:

| Row order | Values/row per thread | Values/row per warp | Bits/row per warp | Warps reading price |
|---|---|---|---|---|
| Sorted by shipdate | 1.21 | 1.45 | 17.1 | 15.0% |
| Shuffled | 1.21 | 3.19 | 31.4 | 45.8% |

Naive eager unpacking is 4.00 values and 46 bits per row at both levels.

Meaning: a warp of 32 threads reads a column if any one of its threads needs it. On shuffled rows, nearly every warp still needs the second and third columns, so most of the per-thread saving disappears (31.4 of 46 bits still read). On sorted rows, whole warps fail together and the saving survives (17.1 bits). This is the first answer to "when do warps erase it?".

### 9.5 Bit-packing vs. run-length encoding (measured, `output_planner.txt`)

| Column | Bit-packed bits/row | RLE, rows sorted by shipdate | RLE, shuffled |
|---|---|---|---|
| l_shipdate | 12 | 0.04 | 95.96 |
| l_discount | 4 | 87.29 | 87.27 |
| l_quantity | 6 | 94.08 | 94.08 |
| l_extendedprice | 24 | 96.00 | 96.00 |

RLE is charged 96 bits per run (value, start, end as three 32-bit numbers, the layout used by Huang et al.). That is a worst-case layout; a (value, length) encoding with narrow integers would be smaller. State this caveat wherever the table is used. The conclusion still holds: RLE compresses only the column the table is sorted by, while bit-packing does not depend on row order.

### 9.6 Filter order: cost matters, and warps change the answer (derived, 2026-11-28)

Using the measured pass rates (shipdate 15.15%, discount 27.29%, quantity 45.97%; TPC-H columns are independent, which the measured reverse-order count confirms) and the bit widths (12, 4, 6; price 24, unpacked late):

| Order | Values/row | Bits/row per thread | Bits/row per warp, shuffled |
|---|---|---|---|
| shipdate → discount → quantity (**current planner**) | 1.21 | **13.31 (worst of 6)** | 31.44 |
| shipdate → quantity → discount | 1.24 | 13.64 | 32.58 |
| discount → shipdate → quantity | 1.33 | 7.98 | 31.46 |
| discount → quantity → shipdate (cheapest per thread) | 1.42 | **7.60** | 32.85 |
| quantity → shipdate → discount | 1.55 | 12.25 | 32.62 |
| quantity → discount → shipdate (the "reverse" baseline) | 1.60 | 9.80 | 32.85 |

Warp model: a warp reads a column with probability 1 − (1 − p)^32, where p is the fraction of rows still alive. It predicts 31.44 bits/row for the planner order, matching the measured 31.4.

Meaning:

- Ordering by selectivity alone ignores that shipdate costs 12 bits while discount costs 4. The textbook rank, (1 − pass rate) / cost (Hellerstein), puts discount first and reads 43% fewer bits per thread.
- At warp level on shuffled data every order lands at 31–33 bits/row, and the selectivity-first order is slightly best.
- So **the best order per thread and the best order per warp differ.** Rule ① should have two modes (thread-level rank and a warp-aware cost) and should know which applies, depending on whether rows are clustered. This is a concrete contribution and matches the deck's wording "order by warp-level cost".

---

### 9.7 Planner at SF 1 in three row orders (measured with `packedjit` on the CPU, 2026-11-29)

Exact counts of what each generated kernel reads (`planner.simulate`, equal to the kernels' own counters). These do not depend on the hardware; only GPU timings are missing. Data: `docs/results/cpu_sf1_planner_{tpch,sorted,shuffled}.csv` (31 queries × 12 configurations per order, all 1,116 answers matched DuckDB).

**Reproduces the midterm prototype exactly** (`packedjit plan --tpch q6`): stage counts 909,455 / 248,078 / 114,160; estimated vs. actual pass 14.45/15.15%, 27.27/27.29%, 46.00/45.97%; 1.21 values per row; per-warp bits 17.10 sorted (prototype 17.1) and 31.43 shuffled (prototype 31.4).

**TPC-H Q6, bits read per row (filters and payload):**

| Kernel | TPC-H order: thread / warp | Sorted by ship date: thread / warp | Shuffled: thread / warp |
|---|---|---|---|
| Naive (`C`, unpack everything) | 46.0 / 46.0 | 46.0 / 46.0 | 46.0 / 46.0 |
| `rank` order (discount > quantity > shipdate) | 7.6 / 31.5 | 7.6 / 25.4 | 7.6 / 32.8 |
| `warp` order (shipdate > discount > quantity) | 13.3 / **28.6** | 13.3 / **17.1** | 13.3 / **31.4** |
| All five rules (`warp` + enc + merge + zone) | 13.3 / 28.6 | **1.5 / 6.9**, 84.8% of chunks skipped | 13.3 / 31.4 |

Meaning: the order that reads least per thread is not the order that reads least per warp, in every row order. The warp-aware planner picks shipdate first, which is right for the GPU. On sorted data the zone maps skip 85% of chunks and the kernel reads 6.9 bits per row per warp instead of 46 (and the warp planner then switches to discount first inside the surviving chunks).

**Across all 31 queries (Q6 and the 30 variants), mean bits per row per warp:**

| Order | TPC-H | Sorted | Shuffled |
|---|---|---|---|
| naive | 53.6 | 53.6 | 53.6 |
| `sql` | 47.1 | 39.1 | 48.4 |
| `selectivity` | 47.2 | 36.3 | 48.5 |
| `rank` | 46.9 | 38.6 | 48.2 |
| `warp` | **46.8** | **36.3** | **48.1** |

- The `warp` order is the best of the four on 31/31 queries for sorted and shuffled data and 26/31 for TPC-H order; where it is not, it is within 0.1% of the best. (That is the "planner vs. hand-tuned" comparison for order, in read volume.)
- Median per thread, staging cuts bits per row from 58.0 (naive) to about 19–24 (59–67% less), but per warp only to 46 on TPC-H and shuffled order (21% less): **on unclustered data warps erase most of the per-thread saving.** On sorted data the warp saving survives (median 34; 32 with block skip, median 36.8% of chunks skipped).
- Rules ② (merge) and ③ (packed constants) do not change what is read, only the instructions, so their effect can only show in GPU time. Level A reads the same bytes as level C (uniform layout); their difference is also only in time.
- Plain columns read 160 bits per row naive (32 per column), 64.7 per thread with all rules: packing is 2.8× fewer bits even before planning.

### 9.8 First GPU run, SF 1 (measured, 2026-11-29, `results/gpu-sf1-20261129-165025/`)

Run by Adithyan with `scripts/run_gpu.sh 1` (commit `d51bd6f`). Machine: **NVIDIA GeForce RTX 5070 Ti Laptop GPU**, compute capability 12.0, 11.9 GiB, driver 615.78, CuPy 14.2.0 with CUDA runtime 12.9 (CuPy's own NVRTC, so the laptop's older `nvcc` did not matter for `packedjit`). At the start the GPU was at 72 °C in power state P4. All kernels in this run used the **old `thread` reduction** (one atomic per thread at the end), since the `reduce` option was added afterwards. Timings are the median of 25 runs after a warm-up launch, CUDA events around the kernel only.

**Correctness (measured).** Everything matched DuckDB on the GPU: Q6 at level P; Q6 with every rule and the unpack counters (6,001,215 / 909,455 / 248,078 / 114,160 values, exactly the simulation; revenue 123141078.2283); Q1; 50 random queries × 15 configurations (0 failures); all 1,116 planner-suite runs (31 queries × 12 configurations × 3 row orders); the levels and cache suites. So `gpu.py`, written and tested only against a stand-in, worked on real CuPy the first time.

**Main finding: kernel time followed the number of rows that pass, not the bits read.** Sorted data, naive packed kernel (`C/uniform`):

| Query | Pass rate | Kernel time |
|---|---|---|
| q6v_5f_1pct | 1% | 0.107 ms |
| Q6 | 1.9% | 0.126 ms |
| q6v_3f_10pct | 10% | 0.50 ms |
| q6v_2f_50pct | 50% | 0.87 ms |

Explanation (**derived**): the launch has 4096 × 256 = 1,048,576 threads, about 5.7 rows each. At the end, every thread that saw at least one passing row issues atomics on the *same* few addresses, and the GPU serializes atomics on one address. The expected number of such threads is `threads × (1 − (1 − pass rate)^5.7)`. Over the 31 queries of the planner suite, a straight line in that number explains the naive packed kernel's time with **R² = 0.996 (sorted) and 0.999 (shuffled)**: about 0.81 ms per million same-address atomics plus 0.04–0.05 ms. The correlation between time and bits read per warp is −0.1 (none). Q1 (6 groups × 6 aggregates per thread) took 8.3 ms in every configuration for the same reason. So this run measured the final atomics, not the planner. The `block` reduction (section 7) is the fix; section 9.9 measures it.

**What the planner still showed (measured, sorted data, where reads differ most):**

| Q6, sorted by ship date | Bits per row per warp (exact) | Kernel time |
|---|---|---|
| Naive packed (`C/uniform`) | 46.0 | 0.128 ms |
| Late unpack only | 25.6 | 0.127 ms |
| `rank` order (per-thread cost) | 25.4 | 0.127 ms |
| `warp` order (per-warp cost) | 17.1 | 0.115 ms |
| All five rules (zone skip: 84.8% of chunks) | 6.9 | 0.108 ms |

The warp-aware order beat the per-thread order by 9%, in the direction the model predicts, and all five rules were 16% faster than the naive packed kernel. q6v_5f_1pct on sorted data: naive 0.111, `rank` 0.101, `warp` 0.093, all rules 0.087 ms. Across the 31 queries, the median ratio "all rules / naive packed" was 0.987 on sorted data (best 0.745) and 1.003 on shuffled data (worst 1.198): with the atomics dominating, the read savings mostly did not show.

**A real negative result (measured):** on shuffled (and TPC-H-order) data, q6v_5f_1pct ran *slower* with staged filters (0.137–0.153 ms) than with all five filters tested at once (0.112–0.117 ms), although staging reads fewer bits per warp (45.8 vs 52.5). The extra branches cost more than the reads they save. The bit-count model ignores this cost; with the atomics fixed, this needs checking again.

**Packed vs. plain (measured):** median ratio packed `C` / plain `P` time 0.97 over the 31 queries, although packed reads 2.8× fewer bytes. Plain Q6 read 91.6 MiB in 0.144 ms (about 670 GB/s, **derived**), probably near this GPU's memory bandwidth. The packed Q6 columns are 32.9 MiB, which may fit in the GPU's L2 cache across the 25 repeats; the runbook now records the L2 size. SF 10 (about 330 MiB packed) avoids the question.

**Specialization, level A vs. C (measured):** with every rule, level A was 1–5% slower on most queries and 40% slower on q6v_5f_1pct (0.195 vs 0.139 ms, shuffled).

**Compile time and the kernel cache, E3 (measured, 50 Q6 queries with different constants):**

| Mode | Compile, total | Cache hits | Run, total |
|---|---|---|---|
| No cache | 4,939 ms | 0 | 9.7 ms |
| Cache keyed by source | 3,345 ms | 1 | 8.8 ms |
| Cache + constants as arguments | 50 ms | 49 | 6.9 ms |

One NVRTC compile takes about 100 ms (35–300 ms across the suites), consistent with the 80–120 ms the October handoff cited. At SF 1 a compile costs several hundred times a run, so passing constants as arguments cuts total time about 90×.

**Problems with this run:**

- *The TPC-H-order planner suite ran about 2.5× slow.* The same kernel took 0.289 ms there and 0.123 ms in the levels suite later, on the same data; the GPU was probably at low clocks when that first suite started (a laptop GPU, hot, maybe on battery). Do not compare its times with the other suites. The runbook now warms the GPU up for 15 s and logs clocks, temperature and power before and after each suite (`gpu_state.csv`).
- *`benchmark_gpu.cu` printed nothing* (section 8).

### 9.9 Second GPU run: block reduction, SF 1 and SF 10 (measured, 2026-11-29)

Run by Adithyan with `scripts/run_gpu.sh 1` (`results/gpu-sf1-20261129-174603/`, commit `534eb02`) and `scripts/run_gpu.sh 10` (`results/gpu-sf10-20261129-175603/`, commit `c92312d`). Same laptop as 9.8 (RTX 5070 Ti Laptop, 46 SMs, **36.0 MiB L2 cache**, 192-bit memory bus, 70 W power cap), now with the block reduction as the default and the `reduce` suite. SF 10 is 59,986,052 rows. Unless stated, times are the minimum of 25 runs (`run_ms_min`); the median is within 0.3–3% of it in every suite, and the report should quote medians, as the proposal says. Analysis scripts were ad hoc (not in the repository); every ratio below is **derived** from the CSV files named.

**Correctness (measured).** Everything matched DuckDB at both scale factors: Q6 plain and planned (SF 10 unpack counts 59,986,052 / 9,099,165 / 2,480,002 / 1,139,264; revenue 1230113636.0101), Q1 with each of `--reduce thread`, `warp`, `block`, 50 random queries (0 failures), and every row of every suite: 1,116 planner runs and 864 reduce runs per scale factor. The CPU suite on the GPU machine: 257 passed, 18 skipped (the clang CUDA checks).

**Which numbers to trust (derived from `gpu_state.csv` and from configs that appear in two suites).**

- Within one suite, repeats agree to 0.3–3% (median / min).
- At **SF 1** the same config timed in the planner suite and in the reduce suite differs by up to 1.9× (sorted order: 10th–90th percentile of the ratio 0.97–1.93). `gpu_state.csv` shows the tpch and sorted suites at about 1065 MHz SM clock and the shuffled suites at about 1600–1700 MHz. SF 1 times are therefore comparable only within one suite.
- At **SF 10** the same config agrees between suites within about 10% (packed configs within 0–11%, plain within ±15%). **SF 10 is the run to quote.**
- The GPU was in power state P4 (memory clock 9001 MHz) at most samples and P2 (11021 MHz) at a few. The samples are taken between suites, when the GPU is idle, so they do not show the clock during a kernel (problem 20).
- **L2 cache:** the packed Q6 columns at SF 1 (33 MiB) fit in the 36 MiB L2; at SF 10 (329 MiB) they do not. Going from SF 1 to SF 10 (10× the rows, shuffled order where clocks were similar), packed configs take 11.0–11.3× longer and plain ones 9.6–9.7×: SF 1 flatters packed kernels by roughly 10–15%.

**1. The atomics are fixed; the reduction is itself a result (`reduce_*.csv`).** Geometric mean of time with per-thread atomics / time with the block reduction, over the 32 queries (31 Q6-shaped plus Q1):

| | TPC-H order | Sorted | Shuffled |
|---|---|---|---|
| SF 1, packed (`C`) | 5.90× (max 18.1×) | 6.03× (max 18.4×) | 5.07× (max 18.8×) |
| SF 10, packed (`C`) | 1.56× (max 2.6×) | 1.66× (max 3.3×) | 1.50× (max 2.4×) |
| SF 10, plain (`P`) | 1.03× | 1.07× | 1.05× |

Per-thread atomics cost about the same absolute time at both scale factors, because the grid is fixed at 1,048,576 threads (Q1: 16.3–17.3 ms with per-thread atomics at SF 10, 20.2–21.3 ms at SF 1). So they dominate small inputs. Per-warp reduction is close to per-block: warp / block geometric mean 1.01–1.14, with single queries ranging from 0.82 to 1.98. Q1 is mixed: at SF 10 the warp version is faster on sorted and shuffled data (4.85 vs 5.61 ms; 8.24 vs 9.99 ms) and slower on TPC-H order (13.8 vs 10.1 ms). The block reduction stays the default.

**2. Packing pays: 2.1–2.25× faster (`planner_*.csv`, SF 10).** Plain `P` / packed `C` geometric mean over 31 queries: 2.18 (TPC-H order), 2.25 (sorted), 2.11 (shuffled). Q6, TPC-H order: 1.66 ms plain vs 0.97 ms packed. Packed Q6 needs 329 MiB of GPU memory against 915 MiB plain (measured, `data_bytes`). At SF 1 the ratio was 1.79–2.49, shuffled flattered by L2. This reverses 9.8's "packed ≈ plain", which was an artefact of the atomics.

**3. Specialization matters much more than the first run suggested (`levels.csv`, SF 10, TPC-H order).**

| Q6 | P plain | A (width, base read at run time) | A + late, chunked | C (constants in code) | C + late | C + enc + late + constants as arguments |
|---|---|---|---|---|---|---|
| ms | 1.377 | 1.837 | 1.514 | 0.623 | 0.622 | 0.927 |

- Level A is **3× slower than C** and even slower than not compressing at all. At SF 1 it is 2× (0.120 vs 0.060 ms). In the planner suite, A with every rule is 1.57–1.70× slower than C with every rule (geometric mean over 31 queries, per row order).
- The first run's "1–5%" was hidden by the atomics.
- This is the opposite of the fused-bitmap paper that moved the focus away from specialization (section 2: 0.8–4.6%). Here the cost is in decoding: run-time shifts and masks plus metadata loads on every value.
- **Break-even** (proposal formula ⌈T_compile / (T_A − T_C)⌉, derived): 59.9 ms / 1.214 ms ≈ **50 runs** at SF 10, about 1,170 runs at SF 1 (70.2 / 0.060).
- Q1 does not benefit from either packing or specialization. All levels take 9.1–9.5 ms at SF 10 and 2.3–2.5 ms at SF 1 (a lone outlier at 16.7 ms and 4.1 ms is probably a clock dip). So Q1 is not limited by memory reads. Likely cause (**hypothesis**): its 36 totals per thread (`acc[36]`, indexed by the row's group) live in slow per-thread "local" memory. Check with `ptxas -v` (problem 18).

**4. Time follows bits read per warp, not per thread (derived, all level-C runs of `planner_*.csv`, 279 per order).** Least-squares line of kernel time against megabytes read per warp (`warp_bits_per_row × rows / 8`):

| | R² vs. warp bits | R² vs. thread bits | R² vs. pass rate | Slope as bandwidth |
|---|---|---|---|---|
| SF 10 TPC-H order | 0.73 | 0.09 | 0.00 | 304 GB/s |
| SF 10 sorted | 0.71 | 0.29 | 0.04 | 376 GB/s |
| SF 10 shuffled | 0.76 | 0.09 | 0.01 | 291 GB/s |
| SF 1 (three orders) | 0.66–0.80 | 0.07–0.34 | 0.01–0.09 | 146–274 GB/s |

- With the atomics gone, the pass rate no longer explains anything.
- Bits per warp explain about three quarters of the variation across queries. This supports the deck's claim that a GPU pays per warp, not per thread.
- The number of filters alone also gives R² 0.58–0.71, because it is correlated with bits read.
- **Within one query, the ranking fails.** Among the 10 level-C configs of one query, fewer warp bits does not mean faster: the median Spearman correlation is −0.32 (TPC-H order), +0.25 (sorted) and −0.16 (shuffled). The bit count ranks queries but not plans (see 6).

**5. The rule ablation (E1, SF 10, `planner_*.csv`).** Geometric mean of time / naive packed (`C/uniform`) over 31 queries; below 1 is faster:

| Config | TPC-H order | Sorted | Shuffled |
|---|---|---|---|
| `C+late` (rule ④ only) | 0.979 | 0.981 | 0.980 |
| `+plan:sql` (staged, query order) | 1.136 | 1.049 | 1.134 |
| `+plan:selectivity` | 1.142 | 0.954 | 1.145 |
| `+plan:rank` (per-thread cost) | 1.142 | 1.093 | 1.140 |
| `+plan:warp` (per-warp cost, rule ①) | 1.133 | 0.954 | 1.136 |
| `+enc` (rule ③) | 1.129 | 0.954 | 1.136 |
| `+merge` (rule ②) | 1.127 | 0.953 | 1.136 |
| `+zone`: all five rules | 1.127 | 0.943 | 1.131 |
| All rules at level A | 1.899 | 1.485 | 1.919 |
| All rules on plain columns | 1.873 | 1.384 | 1.976 |

- **On unclustered data (TPC-H order, shuffled), testing filters one at a time ("staging") makes the kernel about 13% slower,** whatever the order. Rules ②, ③ and ⑤ add nothing measurable on top. This is the 9.8 negative result, now across all queries. The q6v_5f_1pct example, shuffled: 1.05–1.13 ms unstaged (`C+late`, `C`) vs. 1.48 ms with all rules.
- **On sorted data the planner helps by about 6%,** and the order matters as the warp model predicts. Per-warp order and selectivity order: 0.954. Per-thread `rank`: 1.093. Query order: 1.049. So the warp-aware order is about 13% faster than the per-thread one.
- **Zone skipping (rule ⑤) is the largest single win, but only when the filter is on the sort column:**
  - one-filter variants at 1–10% pass rate drop from 0.27–0.31 ms to 0.16–0.18 ms (about −42%);
  - Q6 only from 0.508 to 0.498 ms;
  - on plain columns with zone skipping, q6v_1f_1pct takes 0.095 ms, faster than packed. Once whole chunks are skipped, few values remain and plain has no decoding cost.
- **Rule ④ (late unpack) alone gains only 2%.** A likely reason (**hypothesis**): the CUDA compiler already moves a column's loads inside the `if` that uses them, so the "naive" kernel is not truly eager. Evidence: the same naive packed kernel on q6v_1f_1pct takes 0.271 ms sorted, 0.368 ms TPC-H order and 0.394 ms shuffled. It reads the same bits in every order, so the hardware must be skipping work that the source code does not skip.
- Rules ② and ③ show no effect, as problem 8 predicted (the compiler can do the same rewrite).

**6. Planner regret (derived, SF 10, medians).** This compares the planner's configuration (all five rules, warp order) with the best of the 10 level-C configurations of the same query, which serves as the "hand-tuned" setting:

| | Planner / best, geometric mean | Planner / best, worst | Naive packed / best | Planner faster than naive |
|---|---|---|---|---|
| TPC-H order | 1.20 | 1.68 | 1.05 | 10 of 31 queries |
| Sorted | 1.11 | 1.46 | 1.18 | 16 of 31 |
| Shuffled | 1.19 | 1.58 | 1.06 | 9 of 31 |

So the planner as built beats doing nothing only on sorted data. The missing piece is a rule for **when not to stage**:
- **Likely cause (hypothesis):** staging makes each column's load wait for the previous test, while the all-at-once kernel can issue every load together and overlap their memory latency. This is the classic branching vs. no-branching trade-off for conjunctive selections (Ross, *Selection conditions in main memory*, ACM TODS 2004).
- **The planner already has the information it needs.** Its per-warp estimate says when nearly every warp will need the next column anyway; in that case staging can only cost.
- **Next steps:** confirm with `cuobjdump -sass` and Nsight Compute (section 13), then add the rule.

**7. Kernel cache (E3, `cache.csv`, 50 Q6 queries with different constants).**

| Mode | SF 1 compile / run total | SF 10 compile / run total |
|---|---|---|
| No cache | 3,701 / 4.67 ms | 2,858 / 46.7 ms |
| Cache keyed by source (1 hit) | 3,306 / 4.61 ms | 2,620 / 46.8 ms |
| Cache + constants as arguments (49 hits) | 61 / 4.92 ms | 51 / 64.7 ms |

- With constants as arguments, total time falls 25× at SF 10 (2,904 → 116 ms) and 56× at SF 1.
- **The price is run time:** the shared kernel is 39% slower at SF 10 (64.7 vs. 46.7 ms over 50 runs, about 0.36 ms per run), because the constants can no longer be folded into the code. Compiling a specialized kernel (about 55 ms) therefore pays off once the same query runs more than about 150 times (derived).
- One NVRTC compile takes 40–150 ms in this run.

**Problems with this run:** the prototype benchmark still did not build (section 8). Clocks were logged only between suites (problem 20). SF 1 suites ran at different clocks (above).

### 9.10 Changes made after the second GPU run: evidence and predictions (2026-11-29, on the Mac)

Nothing in this section is a GPU timing. The sources are:
- the SF 10 CSV files (**measured**);
- `planner.simulate` on SF 1 catalogs built locally in the three row orders (**exact counts**);
- PTX from Homebrew clang 23's NVPTX back end at `sm_89` (`tools/ptx_stats.py`; **clang PTX**). These are static counts before ptxas, NVIDIA's final optimizer, so they show tendencies, not times.

Every change keeps the old behaviour as an option, so the next GPU run measures old against new in the same session.

**Re-evaluation against the objectives.**

| Objective | Where we stood | Cause found in the code | Change |
|---|---|---|---|
| E1: the planner helps | +13% slower than no planning on unclustered rows; regret 1.11–1.20 | One test per stage, always. A test saves reads only when whole warps drop out, and every test makes the next load wait. | `--split warp` (1) |
| Rule ⑤ (zone skipping) helps | On sorted rows (SF 10, medians, `+zone` against the same config without it): 13 of 31 queries 5–27% slower (e.g. q6v_5f_90pct 1.379 vs 1.169 ms; q6v_2f_5pct 0.521 vs 0.412 ms), 12 within 5%, 6 faster by 12–42% (all at 1–10% pass rate) | The grid-stride loop tested the zone map on every row (2 loads, 2 comparisons), never skipping loop iterations | Chunk loop (3) |
| Rule ③ (packed comparisons) has an effect | None measured | All arithmetic is 64-bit; packed kernels appear limited by instructions (2) | `--narrow` (2) |
| Q1 / GROUP BY gains from packing | 9.1–9.5 ms at every level | Totals indexed by the run-time group live in local memory (4) | `acc=switch` (4) |
| E2: DuckDB and Sirius | Not started | No code | `bench --suite duckdb / cudf` (5) |
| Know why (SASS, Nsight) | Hypotheses only | No tooling | `scripts/inspect_gpu.sh` (6) |
| M1: hand-written benchmark | Did not build | Host compiler GCC 15 | runbook tries `g++-14/13/12` (section 8) |
| Timing method (5 warm-ups, median) | 1 warm-up | Harness | 5 warm-ups; `packedjit report` uses medians |

**1. Grouping the tests (`--split warp`).** The planner estimates, from the zone maps, the share of warps that still have a live row at each stage (`warp_reach`). It starts a new test only where at most half of the warps that reached the current test still reach the stage (`SPLIT_KEEP = 0.5`). With the `warp` order, each candidate order is costed with the grouping it would get, and ties go to fewer tests.

The threshold is calibrated on the 2-filter queries, which involve exactly one split decision each and were all measured (exact share of warps needing the second column → staged / unstaged median time, SF 1 / SF 10):

| Row order, query | Warps needing column 2 | Staged / unstaged |
|---|---|---|
| sorted q6v_2f_1pct | 0.10 | 0.80 / 0.53 |
| sorted q6v_2f_5pct | 0.22 | 0.89 / 0.94 |
| sorted q6v_2f_25pct | 0.50 | 0.93 / 0.94 |
| tpch q6v_2f_1pct | 0.68 (model 0.96) | 1.07 / 0.87 |
| every other 2-filter query below 90% pass rate (11 queries) | ≥ 0.91 | 0.98–1.43 (20 of the 22 measurements above 1.03) |

The multi-stage sorted queries agree. After the first split, the later stages see the same share (e.g. 0.32, 0.32, 0.31), so the extra tests add waiting and save nothing. Staging those queries wins below a share of about 0.5 (0.73–0.92), is mixed between 0.55 and 0.65 (0.73–1.13), and does not win above 0.7 (1.00–1.30). The 90% pass-rate queries win when staged (0.84–0.94) only because the planner drops filters the catalog proves always true (`q6v_1f_90pct`: "discount between 0.00 and 0.10" is the whole column). A grouped kernel keeps that.

The rule is the classic branching against no-branching choice for conjunctions (Ross, *Selection conditions in main memory*, ACM TODS 2004), decided per warp from catalog facts. **Calibrated on this GPU; to be confirmed.**

Exact plans on SF 1 data:
- TPC-H and shuffled order: Q6 becomes one test, reading 33.0 bits per warp, the same as the unplanned `C+late` kernel. That kernel measured 0.640 ms against 0.968 ms staged (SF 10, shuffled).
- Sorted, no zone skipping: ship date, then one test for discount and quantity. That is 17.10 bits per warp, identical to fully staged, with one fewer test.

**Prediction (derived):** on TPC-H and shuffled order, every one of the 31 queries becomes one test. Using the measured `C+late` time as an upper bound (a one-test planned kernel is `C+late` plus dropped always-true filters), the planner's regret falls from 1.20 to at most about 1.02, and it is never slower than the naive packed kernel by more than `C+late` was. Sorted order cannot be predicted from the old data, because it depends on the chunk loop (3).

**2. Packed kernels appear limited by instructions, not memory; `--narrow`.** Per-row loop of Q6, clang PTX:

| Kernel | Loop instructions | of which 64-bit integer |
|---|---|---|
| P (plain) | 24 | 9 |
| C (packed) | 69 | 43 |
| C `--narrow` | 58 | 19 |
| A (encoding read at run time) | 121 | 75 |

The GPU has no 64-bit integer ALU, so each 64-bit operation costs at least two machine instructions. That puts packed Q6 at roughly 112 instructions per row and plain at about 33.

Rough estimate (derived; it assumes 1.6 GHz and one warp instruction per scheduler per clock, 46 SMs × 4 schedulers): 60M rows × 112 / 32 ≈ 2.1×10⁸ warp instructions ≈ 0.7 ms. Measured: 0.62 ms. The same estimate gives about 0.2 ms for plain against 1.38 ms measured. So plain is memory-bound and packed is probably instruction-bound. That would also explain:
- why level A (about 1.75× C's instructions, plus dependent metadata loads) is 3× slower;
- why removing always-true comparisons saved about 10%.

`--narrow` makes the row index, the packed reads (two 32-bit words and a funnel shift) and the packed comparisons 32-bit, and keeps sums 64-bit. It applies only when the catalog proves rows × width < 2^32; SF 10's widest column (`l_orderkey`, 26 bits) gives 1.56×10⁹. It also gives rule ③ something to save: a packed comparison is now a 32-bit comparison.

**Prediction:** if packed kernels are instruction-bound, `--narrow` makes them up to about 30% faster (77 vs 112 machine-instruction equivalents per row), and plain kernels are unaffected. Nsight's SpeedOfLight section (6) tests the premise directly.

**3. Zone maps checked once per chunk.** With `--zone`, the kernel now loops over chunks: each block takes whole chunks and tests the zone map once per chunk, and its threads stride over that chunk's rows. A skipped chunk costs one test per block, not two loads and two comparisons per row. Warps still cover 32 aligned consecutive rows, so the counts stay exact (tested at several launch sizes). Clang PTX for sorted Q6: 69 instructions per row instead of 80. `--zone-check row` keeps the old loop.

**Prediction:** zone skipping is never slower than no zone skipping by more than noise, and keeps its −42% on one-filter queries over the sort column.

**4. Q1's totals in registers.** Clang PTX of Q1 at level C with the totals indexed by the run-time group: a 288-byte local array (6 groups × 6 totals × 8 bytes), with 221 local loads and 223 local stores in the kernel. With a `switch` on the group (every index constant) and `#pragma unroll` on the loops over the totals: 0 bytes, for every reduction (tested in `test_ptx.py`). The per-row loop is 129 PTX instructions with no local-memory traffic, against 107 with it.

**Prediction:** Q1 gets faster and, freed from local memory, starts to show the effect of packing. The size of the gain is unknown; `ptxas` may differ from clang, and `inspect_gpu.sh` reports the real LOCAL bytes.

**5. E2 baselines (code ready, not yet run on the GPU).**
- `bench --suite duckdb`: DuckDB on an in-memory copy of its table, all CPU threads, 5 warm-ups and the median of 25 runs, checked against DuckDB's own answer.
- `bench --suite cudf`: cuDF on the same plain integer columns level P reads, as DataFrame operations with 64-bit arithmetic. pandas stands in for cuDF in tests. A first version kept pandas' int32 arithmetic and overflowed on Q1's charge term; that is fixed, and it now matches the reference on Q1, Q6, the 30 variants and 60 random queries (a one-off check), and on 25 more random queries in `test_tools.py`.
- Sirius is not wrapped.
- `packedjit report` puts ours, DuckDB and cuDF side by side, with GPU memory.

**6. `scripts/inspect_gpu.sh`.** For nine kernels it records:
- the SASS from CuPy's own NVRTC compile (CuPy caches each kernel as a `.cubin`, so no host compiler is involved), via `cuobjdump -sass`;
- registers and local memory per thread (`cuobjdump -res-usage`);
- if counters are allowed, Nsight Compute's SpeedOfLight, MemoryWorkloadAnalysis, WarpStateStats and Occupancy sections.

The nine kernels: Q6 at P, A and C; C `--narrow`; staged; grouped; grouped `--narrow`; Q1 `index` and `switch`. It runs on TPC-H and sorted order. This answers problem 5 (does the compiler move loads?) and tests the instruction-bound premise of 2.

**7. A test-harness crash, found and fixed.** With the new tests, the full suite aborted in the twin. The cause: on macOS each loaded library with `__thread` variables takes one of 512 pthread keys. Reproduced with 600 trivial libraries, which abort between the 500th and the 600th. The twin now passes `blockIdx` and `threadIdx` to the kernel as hidden parameters. A stress check of 650 kernels in one process passed. The GPU path never used the twin.

**What the next GPU run must show (each is falsifiable; outcomes in section 9.11):**
1. `C+enc+late+plan:warp+merge+zone+split:warp` is not slower than `C/uniform` on TPC-H and shuffled order, and its regret is ≤ 1.05 there. If not, the threshold or the grouping is wrong.
2. With the chunk loop, `+zone` is never meaningfully slower than the same config without it. The old per-row check is `+zone:row`, the exact all-rules kernel of both runs.
3. `+narrow` speeds up packed kernels and not plain ones. Nsight shows packed Q6 nearer the compute limit than the memory limit. If packed kernels turn out memory-bound, the premise of 2 is wrong and the speedup should be small.
4. Q1 `acc=switch` is faster than `acc:index`, and `inspect_gpu.sh` shows LOCAL 0 for it.
5. E2: times for DuckDB, and for cuDF if it installs.

### 9.11 Third GPU run: the changes of 9.10, SF 10 and SF 1 (measured, 2026-11-29)

Run by Adithyan with `scripts/run_gpu.sh 10` (`results/gpu-sf10-20261129-212553/`, commit `ef35c9e`) and `scripts/run_gpu.sh 1` (`results/gpu-sf1-20261129-221944/`, commit `0fcf47b`). Same laptop, now with cuDF 26.10 and `g++-14` installed. All numbers are medians of 25 runs (`packedjit report <folder>` prints every table). Ratios are **derived**.

**Correctness (measured).** Every record of every suite matched DuckDB: 1,674 planner runs, 864 reduce runs, levels, cache, 32 DuckDB and 32 cuDF runs, 50 random queries. The CPU suite on the GPU machine: 285 passed, 29 skipped (clang and PTX checks).

**Trust (derived).**
- The unchanged kernels ran within about 3% of the second run: naive packed, third / second run, 0.97–0.98 per row order. Comparing the two runs is valid.
- The same configuration in two suites agrees within 1–4% on average, and within 1% for planned kernels. Single comparisons against the naive packed kernel still vary ±10–15% (10th–90th percentile 0.85–1.10), so quote geometric means, not "faster on k of 31".
- The clock trace saw the GPU busy (utilization ≥ 50%) in only a few samples per suite: between kernels the host compiles and the GPU idles.

**The five predictions of 9.10:**

| # | Prediction | Outcome (SF 10) |
|---|---|---|
| 1 | Grouped planner not slower than naive packed on TPC-H and shuffled order, regret ≤ 1.05 | **Held on TPC-H order** (0.956 of naive, regret 1.035). **Narrowly missed on shuffled** (1.006, regret 1.067), where it matches `C+late` (0.997) as the upper-bound argument said. |
| 2 | Zone skipping no longer slower than no zone skipping | **Held.** Sorted: `+zone` / no zone = 0.764 (gm); 18 queries faster, 2 slower by > 5%. The old per-row check in the same run: 0.993, 13 slower. |
| 3 | `--narrow` 10–20% faster for packed kernels, not plain; packed kernels instruction-bound | **Failed at SF 10.** Packed Q6 −5% (levels suite); planner suite −0.2% to −3.5%; with the planner −1% to −2%; plain −3% to +3%. **At SF 1 it gave −8% to −13%** (planner + narrow vs planner, per row order). The premise was wrong at SF 10 (below). |
| 4 | Q1 with totals in registers faster than `acc:index` | **Held, strongly:** 2.78 vs 17.76 ms in the same run (6.4×); vs the second run's 9.14 ms, 3.3×. LOCAL 0 not checked on the GPU (inspection failed, below). |
| 5 | E2 times for DuckDB and cuDF | **Obtained** (below). |

**The planner, before and after (time / naive packed, gm over 31 queries, SF 10):**

| Configuration | TPC-H order | Sorted | Shuffled |
|---|---|---|---|
| All rules, as in runs 1–2 (`+zone:row`) | 1.113 | 0.961 | 1.178 |
| All rules, chunk zone loop | 1.115 | 0.740 | 1.173 |
| + grouped tests (`split:warp`) | **0.956** | **0.619** | **1.006** |
| + 32-bit (`narrow`) | 0.935 | 0.612 | 0.988 |
| `C+late` (no planner) | 0.982 | 1.004 | 1.009 |

Planner regret (its configuration / best configuration of the same query):

| | TPC-H | Sorted | Shuffled |
|---|---|---|---|
| Old planner (`+zone:row`) | 1.205 | 1.578 | 1.250 |
| New planner (`split:warp`), against the 64-bit configurations | 1.035 | 1.017 | 1.067 |
| New planner + narrow, against the 32-bit configurations | 1.000 | 1.007 | 1.012 |

So, against the naive packed kernel, the planner went from +11% / −4% / +18% to −4% / −38% / +0.6%. The sorted-data gain comes from the chunk loop (−23% against the per-row zone check) and the grouping (a further −16%). The SF 1 run agrees: grouped planner 0.953 / 0.707 / 0.950 of naive; regret 1.009–1.011.

**Where the new planner still loses (worst regret, SF 10):**
- **TPC-H order, `q6v_2f_1pct` (1.17).** The planner's zone-map model estimated that 96% of warps reach the second filter; the exact share is 68% (problem 7: rows in TPC-H order are mildly clustered within a chunk). It therefore fused a test whose split would have won.
- **Shuffled, `q6v_4f_90pct` and `q6v_5f_90pct` (1.22–1.23).** One test per stage beat one shared test, although nearly every warp needs every column. Not explained; the machine code was not captured (below).

**Why `--narrow` did little at SF 10: packed Q6 is close to memory-bound (derived).** If the unplanned packed kernel reads all four columns, it moves 345 MB in 0.626 ms, about 551 GB/s, against 707 GB/s for the plain kernel (960 MB in 1.358 ms). It runs at about 78% of the bandwidth the plain kernel reaches, so it cannot be mainly instruction-bound. The estimate in 9.10 part 2 (an issue-rate estimate from clang PTX counts) overstated the instruction cost: ptxas optimizes further, and the GPU overlaps instructions with memory.

At SF 1 the packed columns (33 MiB) fit in the 36 MiB L2 cache, memory matters less, and the same change gave −8% to −13%. Level A stays 2.7× slower than C on Q6. Its cost is dependent metadata loads and variable shifts, not bandwidth.

**Q1 now benefits from packing and specialization:**

| Q1, SF 10 | ms |
|---|---|
| Plain P | 4.15 |
| A | 4.27 |
| C | 2.78 |
| C + narrow | 2.59 |
| C, totals indexed by group (`acc:index`, the old kernel) | 17.76 |

In the second run every level took 9.1–9.5 ms. The `acc:index` kernel itself varied between runs (9.1 and 17.8 ms): local-memory traffic is sensitive to cache state.

**Specialization and the kernel cache (E3):**
- C / A: 0.375 on Q6 (2.7×) and 0.652 on Q1 (1.5×).
- All rules with grouping, A / C: 1.83 (TPC-H order), 1.49 (sorted), 1.79 (shuffled).
- Break-even of C against A on Q6: 55 runs.
- Cache: 50 Q6 queries took 2,852 ms with no cache and 95 ms with cache + constants as arguments (30×). The run-time cost of passing constants as arguments fell from 39% to 6% (49.7 vs 46.7 ms over 50 runs). With constant arguments the kernel checks every stage's zone map, which used to happen on every row and now happens once per chunk.

**E2 baselines (SF 10, TPC-H order):**
- DuckDB: 24 threads, in-memory table.
- cuDF 26.10: default allocator, DataFrame operations with 64-bit arithmetic, not tuned.
- Ours: kernel time only (columns already on the GPU, compile excluded).

| | Q6 | Q1 | 31 Q6-shaped queries (gm) |
|---|---|---|---|
| DuckDB (CPU) | 15.7 ms | 105.1 ms | — |
| cuDF (GPU) | 84.0 ms | 463.7 ms | 4.1× slower than DuckDB |
| Ours, plain | 1.47 ms | 4.15 ms | 9.9× faster than DuckDB |
| Ours, packed | 0.84 ms | 2.78 ms | 21.9× faster than DuckDB |
| Ours, planner + narrow | 0.76 ms | — | 23.4× faster than DuckDB (12× against a compressed DuckDB, 9.13), 95× faster than cuDF |
| GPU memory, Q6 / Q1 | packed 329 / 379 MiB | cuDF and plain 915 / 1,602 MiB | |

Caveats for the report:
- **The DuckDB times above are an uncompressed in-memory table, and ours are kernel times only.** Section 9.13 has the fairer numbers: about 12× against a compressed DuckDB, and slower than it end to end on about half the queries before the planning fix. Do not quote 22× alone.
- A cold query also pays about 50–60 ms of NVRTC compile, more than DuckDB's 15.7 ms for Q6. The kernel cache (E3) is what makes repeated queries fast.
- cuDF runs one GPU kernel per operation and allocates intermediates without a memory pool. An RMM pool allocator and tuned expressions would make it faster, so its number is an upper bound.
- Sirius was not tried.

**What did not work in this run:**
- **`inspect_gpu.sh` captured no machine code.** CuPy's cache files are not bare cubins (`cuobjdump`: "does not contain device code"). The script now extracts the ELF image itself. The cache files were not committed, so this run's SASS is lost.
- **Nsight Compute was refused access to the performance counters** (`ERR_NVGPUCTRPERM`).
- **The prototype benchmark** now builds with `g++-14`, but 6 errors remain: glibc's `mathcalls.h` (`cospi`, `sinpi`, `rsqrt` and their float versions) conflicts with CUDA 12.8's `math_functions.h`. A newer CUDA toolkit is the likely fix (unverified). M1 is already met by the generated plain and packed kernels.

### 9.12 Sirius comparison: the harness (2026-11-29, branch `sirius`; attempts in 9.13 and 9.14)

Sirius (CIDR 2026), the GPU baseline named in the deck, can now be timed on the same queries as our kernels and DuckDB: `scripts/run_sirius.sh [SF]`.

**Facts about Sirius used here**, from its README and docs (github.com/sirius-db/sirius, read 2026-11-29; the first attempt did not get as far as running it, section 9.13):
- **Install.** A DuckDB extension, `INSTALL sirius; LOAD sirius;`, a core extension since DuckDB 2.0.1, Linux only.
- **Requirements.** Compute capability 7.5+, a CUDA 12 driver ≥ 570.26, glibc ≥ 2.28, and `io_uring` enabled. WSL and the RTX 50 series are not mentioned.
- **Execution.** It intercepts ordinary DuckDB SQL. Unsupported operators fall back silently to the CPU unless `enable_duckdb_fallback = false`.
- **Pinning.** `CALL pin_table(format = 'duckdb', name = ..., tier = 'gpu')` keeps a table on the GPU. The table must be in a database file and checkpointed. Pinned tables are compressed by default (`pin_table_compression`).
- **Memory.** By default Sirius claims 95% of GPU memory and pins 90% of host RAM. It is capped through a YAML file (`SIRIUS_CONFIG_FILE`): `sirius.memory.gpu.usage_limit_fraction` and `sirius.memory.host.capacity_bytes`.

**What the harness does** (`baselines.run_sirius`):
- **Setup.** It caps Sirius at 80% of GPU memory and 4 GiB of pinned host memory (overridable). It copies the 8 `lineitem` columns the queries read (of 16) from DuckDB's TPC-H file into a database file in the catalog's row order, checkpoints, and pins it on the GPU. The whole table would not fit uncompressed on a 12 GB GPU, and the subset keeps the memory comparison like for like. The copy is deleted after each row order.
- **Timing.** It times Q1, Q6 and the 30 variants (5 warm-ups, median of 25, wall clock) with fallback off, so a query Sirius cannot run on the GPU is recorded as failed instead of being timed on the CPU. It does this twice: with Sirius's compression (`sirius`) and without (`sirius-raw`).
- **Memory.** It records the change in `nvidia-smi` memory used when the columns are pinned. A failed pin (for example out of memory without compression) is recorded for every query of that mode, and the run continues.
- **CPU pass.** It then times the same process with `gpu_execution = false` (`sirius-cpu`).
- **Checking.** Every answer is checked against DuckDB.

**In the same session**, per row order, the runbook also times:
- our kernels: plain, naive packed, and the planner's choice;
- our engine end to end (SQL in, rows out, kernel cached: bind, plan, generate, launch, result copy, decoding), which is the fair comparison with the wall-clock times of DuckDB and Sirius;
- DuckDB on the same ordered copy.

`packedjit report` prints, per order, every system side by side, and each system's geometric-mean time relative to our planner kernel.

**Dependency change.** The project now requires DuckDB ≥ 2.0.1. All 314 earlier tests passed on 2.0.1 before the switch (319 with the new harness tests).

**Caveats to state in the report:**
- Sirius is a general SQL engine. It pays for plan conversion (Substrait) and runs generic operators; we compile one kernel per query. Compare it with our end-to-end numbers, not only kernel times.
- Memory scope: Sirius pins the 8 columns all 32 queries use together; ours holds only each query's columns. Compare with our per-query figures accordingly (Q1 uses 7 of the 8).
- Untested by us: whether Sirius loads under WSL on the RTX 5070 Ti Laptop, whether `io_uring` is enabled there, and whether TPC-H `DECIMAL` and `DATE` columns run on its GPU path (its README lists both as supported).

### 9.13 First Sirius attempt, and what the planner costs (measured, SF 10, 2026-11-30, `results/sirius-sf10-20261130-130602/`)

**Sirius did not run.** `INSTALL sirius` fetches a small loader; `LOAD sirius` then downloads the GPU backend (`sirius_cuda13`, 727 MB compressed). That install failed in all four processes after 60–67 s, and Sirius reported "queries run on DuckDB's CPU engine". `LOAD sirius` succeeds anyway, so our check passed; the pin then failed on a setting only the backend defines, and all 192 `sirius`/`sirius-raw` records are empty. The cause is a 100 MiB download limit in DuckDB's built-in HTTP client, **not a timeout** as this section first said; section 9.14 has the reproduction. DuckDB's Sirius page lists Blackwell GPUs as supported. The `sirius-cpu` column of this run is plain DuckDB on a checkpointed database file.

**The DuckDB baseline of 9.11 was too weak.** It is an in-memory table that is never checkpointed, which DuckDB leaves uncompressed. The checkpointed file (compressed) was 1.88×, 2.02× and 1.92× faster (TPC-H, sorted, shuffled). Reproduced on the Mac at SF 1, where the stored segments are 100% `Uncompressed` in memory and bit-packed on file: Q1 16.1 vs 9.8 ms, Q6 unchanged. That compression explains the laptop's difference is an inference. Geometric means over 32 queries:

| Times ours is faster | TPC-H | Sorted | Shuffled |
|---|---|---|---|
| Our planner kernel vs DuckDB in memory (as in 9.11) | 23.1× | 22.6× | 23.8× |
| Our planner kernel vs DuckDB checkpointed file | **12.3×** | **11.2×** | **12.4×** |
| Our engine **end to end** vs DuckDB in memory | 1.45× | 0.81× | 1.45× |
| Our engine **end to end** vs DuckDB checkpointed file | 0.77× | 0.40× | 0.75× |

The first two rows compare kernel time alone with a whole query; the last two compare like with like. End to end, ours was **slower** than DuckDB's file on 16, 22 and 17 of 32 queries.

**Kernel times reproduce.** Planner's choice against the naive packed kernel: −4%, −38%, −6% (third run, its 31 queries, the same configuration: −6%, −39%, −1%). It was more than 2% slower than naive on 9, 5 and 9 of 32 queries, up to 40% on individual 1–2 filter queries.

#### Planner overhead (for the report)

The planner runs on the CPU before every query (a kernel-cache hit saves the compile, not the planning). As built for the first four runs it cost far more than it saved, and we missed it for three runs because we compared kernel times only: the third run's `codegen_ms` already shows it.

Median ms, TPC-H order, SF 10 (laptop; generation = bind + plan + generate, no compile):

| Filters | Generation with planner | Generation, naive packed | Kernel time the planner saves | Ours end to end | DuckDB file |
|---|---|---|---|---|---|
| 1 | 1.9 | 0.6 | −0.08 | 2.1 | 7.0 |
| 2 | 6.6 | 0.7 | −0.03 | 7.4 | 9.3 |
| 3 | 15.0 | 0.7 | 0.11 | 17.7 | 11.9 |
| 4 | 55.5 | 0.7 | 0.17 | 58.5 | 14.0 |
| 5 | 314.3 | 0.8 | 0.18 | 303.9 | 16.3 |

- Largest kernel saving on any query: 0.63 ms. Largest planning cost added: 363 ms.
- **Queries where the saving exceeded the cost: 0 of 32 in every row order** (1 of 93 in the third run).
- Cause: the search recomputed the warp model over all 58,581 chunks for each of k! filter orders (about 2k passes per order). On the Mac at 5 filters, 98% of planning was this search.

**The fix (2026-11-30, `planner.WarpModel`).**
1. The share of warps alive when a filter runs depends on *which* filters ran before it, not on their order. One number per subset (at most 2^k) replaces k! × 2k passes. Orders are then searched with scalar arithmetic, dropping a prefix once it costs more than the best order.
2. A column with the same min/max in every chunk (discount, quantity and tax at SF 10) counts as one number.
3. Above 4,096 live chunks, the model is evaluated on 4,096 evenly spaced ones. Which chunks block skipping drops is still computed exactly.

Planning time on the Mac, SF 10, median ms of `make_plan` (measured; old → new):

| Filters | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| TPC-H | 0.8 → 0.05 | 4.4 → 0.10 | 11.7 → 0.14 | 46.0 → 0.25 | 256 → 0.49 |
| Sorted | 0.8 → 0.04 | 4.4 → 0.10 | 11.1 → 0.18 | 43.9 → 0.30 | 239 → 0.51 |
| Shuffled | 0.8 → 0.05 | 4.4 → 0.09 | 11.6 → 0.14 | 45.8 → 0.26 | 259 → 0.46 |

**Does it choose the same plans? (measured, SF 10, three orders, 5 seeds of variants)** With the planner's setting (`split=warp`, zone maps on): 480 of 480 identical. All four settings: 1,890 of 1,920; the other 30 are in the `split=each` ablation on sorted rows and cost under 0.0001% more in the exact model (ties). For seed 0, all 96 query/order pairs generate exactly the kernel source the GPU ran (same signature).

**Does it pay off now? (derived, not measured on the GPU machine)** Generation time the planner adds on the Mac, against the kernel time it saved on the laptop: it pays off on 8 of 32 queries in TPC-H order, **20 of 32 on sorted rows**, 8 of 32 shuffled. The reasons it does not pay off elsewhere are now the small kernel savings on unclustered rows, not only planning time. Planning cost no longer grows with the table, while kernel savings do, so larger tables favour it (untested). **The rerun measured it, and this projection was too optimistic:** 4, 11 and 2 of 32 (section 9.14).

**What the report should say.** An optimizer's own cost has to be counted. Exhaustive per-chunk costing is affordable only with the subset trick and sampling. Kernel-only comparisons hid a planner that never paid for itself; every planner result must be given with and without planning time. State the laptop's old figures, the fix, and the rerun's figures together.

**Other fixes after this run:**
- **Sirius install.** `load_sirius` loads `httpfs` before Sirius, which is what removes the download limit (section 9.14). It also sets `http_timeout` (900 s then, 60 s since 9.14) for both the session and the database, because in DuckDB 2.0.1 a plain `SET` reaches only the current connection while Sirius's loader installs through the database instance. It requires `sirius_status().backend_loaded` and reports `fallback_reason`. The check runs under the same memory caps as the runs (a successful load without them would pin 90% of host RAM). `SKIP_SIRIUS=1` runs the rest without Sirius.
- **DuckDB baseline.** `--suite duckdb` times `duckdb-file` (checkpointed, compressed; the one to lead with) and `duckdb` (in memory, uncompressed), and records the storage DuckDB actually used.
- **`sirius-cpu` is not plain DuckDB** once Sirius loads: its docs say it disables some DuckDB optimizers. Use `duckdb-file`.
- **Report.** Regret is "n/a" when no alternative configuration was run (this run's `report.md` shows 1.000 and 0/32, which mean nothing); "wrong" and "not run" are separate; each system is compared with our end-to-end time; section 10 reports planning overhead. `codegen_ms` is now a median of 5 instead of one call.
- **Script.** It could end before the report if the `nvidia-smi` trace had already exited (found in a dry run).

### 9.14 Second Sirius run: why the install failed, and the rerun's results (SF 10, 2026-11-30, `results/sirius-sf10-20261130-152732/`, commit `65aae8c`)

**Sirius was skipped** (`SKIP_SIRIUS=1`), so there are still no Sirius numbers. The output of any failed check was not committed, so **why it was skipped is unknown**.

#### Why the first install failed (measured, reproduced on Linux arm64 in Docker, DuckDB 2.0.1, stub driver reporting CUDA 13.4)

- **Cause.** Without `httpfs` loaded, DuckDB downloads extensions with its built-in client (vendored cpp-httplib 0.53.1), whose default limit on a response body is 100 MiB (`CPPHTTPLIB_PAYLOAD_MAX_LENGTH`). Sirius's CUDA 13 backend is 727 MB for x86-64 (819 MB for arm64). No network and no timeout could have made the first attempt work.
- **Reproduction.** The first attempt's two statements give the same messages, after 83.7 s. The reason it did not record is `Failed to read connection`.
- **Control.** From a local server, 104,857,599 and 104,857,600 bytes download; 104,857,601 and 727,000,000 bytes fail after 4 tries with that error.
- **Timing (derived).** 4 tries on each of 2 servers (DuckDB has a backup) at 100 MiB are 839 MB, or about 13 MB/s over the laptop's 60–67 s.
- **The fix was in `65aae8c`, for another reason.** It loads `httpfs`, which uses libcurl and has no such limit: the arm64 backend installed in 81 s and, with today's check, in 82 s. In the container it then stops for want of `libnvidia-ml.so.1`, as expected.
- **`http_timeout` is not a time limit on the download.** httpfs sets `CURLOPT_TIMEOUT` to 0 and uses the setting as the connection timeout and the low-speed time (below 1 KB/s). Measured with `http_timeout = 5`: a steady 16 s download succeeds; a stalled one fails after 50 s (4 tries) with `Timeout was reached`; a dropped connection fails after 4 tries with `Failure when receiving data from the peer`. Each try starts again from byte 0, and each server gets 4. At 900 s, a permanent stall would therefore hold one server's 4 tries for about an hour (derived). It is now 60 s.
- **What the backend needs.** `libcuda.so.1`, `libnvidia-ml.so.1` and glibc 2.28 (from its ELF headers). The install peaked at 2.9 GB of memory. Installing it from a downloaded file does not work with signature checks on: its signature is trusted only from the community repository.

**WSL is not a known blocker.** Sirius issue [#1873](https://github.com/sirius-db/sirius/issues/1873) (September 2026) reports a correct GPU query on WSL2 (RTX 4060, kernel 6.18.33.2, the same as the laptop's), with an absolute `host.capacity_bytes` because WSL reports the GPU's NUMA node as -1. Our `sirius.yaml` sets that too. It was an older source build on another GPU, so it does not prove our case.

**The check now saves its reason.** `python -m packedjit.baselines` runs the check in a child process and saves everything printed, the machine facts (driver libraries, memory, `io_uring`, disk), the extension files before and after, and how it ended (exit code, crash signal, Ctrl-C) to `sirius_load.txt`. `SKIP_SIRIUS=1` copies the last saved check into the run's folder.

#### What the rerun measured

All 576 answers match DuckDB. All 288 kernels (96 per row order) have the signatures of the first Sirius run.

| SF 10, 32 queries (geometric means) | TPC-H | Sorted | Shuffled |
|---|---|---|---|
| Our planner kernel vs DuckDB checkpointed file | 12.9× faster | 13.1× | 13.5× |
| Our engine **end to end** vs DuckDB checkpointed file | **6.38× faster** | **4.10×** | **6.35×** |
| Our engine end to end vs DuckDB in memory | 11.45× | 8.48× | 11.32× |
| Queries where end to end beats the file (first Sirius run) | 32 (16) | 32 (10) | 32 (15) |
| Planner vs naive packed, kernel time | −2.8% | −39.7% | −6.5% |
| Planner slower than naive by more than 2%, kernel time | 9 of 32 | 4 of 32 | 8 of 32 |
| Planner vs naive packed, **kernel + generation** | **+16.1%** | **+2.2%** | **+15.7%** |
| Queries where the planner's kernel saving exceeds its added CPU time | **4 of 32** | **11 of 32** | **2 of 32** |

Generation with the planner, median ms on the laptop by number of filters (first Sirius run → rerun):

| Filters | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| TPC-H | 1.92 → 0.36 | 6.56 → 0.45 | 14.99 → 0.64 | 55.49 → 0.75 | 314.28 → 0.97 |
| Sorted | 2.13 → 0.37 | 6.90 → 0.52 | 15.07 → 0.74 | 55.41 → 0.87 | 315.28 → 1.12 |
| Shuffled | 1.88 → 0.48 | 6.54 → 0.52 | 14.77 → 0.66 | 54.22 → 0.76 | 320.51 → 1.05 |

- **The overhead fix works:** generation is at most 1.2 ms on any query, with the same kernels, and end-to-end time is about 8× lower.
- **Planning still rarely pays for itself at SF 10.** The planner adds a median 0.22, 0.35 and 0.29 ms of CPU time and saves 0.08, 0.29 and 0.10 ms of kernel time (TPC-H, sorted, shuffled).
- **The projection of 8 / 20 / 8 was wrong** (measured 4 / 11 / 2). It combined the Mac's planning times with the laptop's kernel savings; on the laptop the planner adds 0.5–0.7 ms at 5 filters.
- **Not tried:** caching the plan of a repeated query with the kernel would remove the cost on a hit; larger tables should favour the planner, since its cost no longer grows with the table.

---

## 10. Known problems, discrepancies and pitfalls

Fixed on 2026-11-29 (kept here so the history is clear):

- ~~The twin aborted once a process had loaded about 500 kernels~~ (macOS gives each loaded library with thread-locals one of 512 pthread keys). `blockIdx`/`threadIdx` are now hidden kernel parameters (section 9.10, part 7).
- ~~The zone check ran on every row~~ (two zone-map loads and two comparisons per row in an instruction-bound kernel; on sorted data it made 13 of 31 queries 5–27% slower and helped 6). Chunk loop since section 9.10, part 3; `--zone-check row` keeps the old loop. **To be confirmed on the GPU.**

- ~~Kernel time was dominated by the final atomics~~ (found in the first GPU run, section 9.8): every thread with a passing row did same-address atomics. The default is now a warp-and-block reduction (`--reduce block`); `--reduce thread` keeps the old behaviour for comparison. Correct on the twin (which runs the shuffles and shared memory with real threads) and on the GPU; timed in section 9.9 (per-thread atomics were 1.5–1.7× slower at SF 10 and 5–6× at SF 1, geometric mean).
- ~~The runbook lost error messages and could start a suite with a cold GPU.~~ `run_gpu.sh` now keeps `nvcc` and run-time errors of the prototype benchmark, warms the GPU up, and logs its clock state.

- ~~Two codebases that do not connect.~~ The planner is now `packedjit/planner.py`, wired into the generator; the prototype is kept in `prototype/` as a record and a cross-check.
- ~~Rule ① orders by selectivity only.~~ Four orders now, including per-thread cost (`rank`) and per-warp cost from zone maps (`warp`).
- ~~Rules ② and ⑤ not implemented; no per-chunk min/max.~~ `--merge` and `--zone`; zone maps are stored per column.
- ~~No unpack counter.~~ `--count` in the kernel, and `planner.simulate` for exact per-thread and per-warp counts.
- ~~Q1 overflow at SF 10 unchecked.~~ The binder bounds every sum from catalog min/max: Q1 fits up to about 81 million rows (SF 13), so SF 10 is safe. Queries that could overflow are refused (`OverflowRisk`) instead of wrapping. Random queries at SF 1 found one such case (a sum over `l_orderkey` products), which every backend had computed wrongly in the same way.
- ~~The kernel cache key included comments,~~ so two queries differing only in constants never shared a compiled kernel even with `--const-args`. `Kernel.signature` now ignores comment lines.
- ~~The prototype benchmark ran its warp vote inside timed launches.~~ Now only when counting.

Still open:

1. **The planner as built was slower than no planning on unclustered data** (section 9.9, parts 5 and 6). **Addressed in code, not yet confirmed on the GPU:** `--split warp` groups tests where a split would not drop half the warps (section 9.10, part 1); predicted regret on TPC-H and shuffled order about 1.02. The threshold (0.5) is calibrated on one GPU's data.
2. **The Gemini chat's numbers differ from the real outputs.** It says 247,942 rows pass stage 2 (real: 248,078), reverse order 9,630,493 values (real: 9,626,446), planner 7,272,772 (real: 7,272,908), and "45.9% of warps skip price" (real: 45.8% of shuffled warps *read* price). Use only recorded outputs.
3. **Compile-time figures disagreed:** 80–120 ms per NVRTC call (October handoff, citing the CUDA Multiverse paper), 75–135 ms (written proposal), 15–40 ms (Gemini chat). **Measured on the RTX 5070 Ti Laptop: about 100 ms per compile (35–300 ms)**, so the Gemini figure was wrong.
4. **Not checked against the papers:** the Huang et al. figures on deck slide 3 (Q19 at SF 300: 65.3 vs. 17.5 GiB; Q1 and Q17 fit only when compressed). The two closest papers (GPU-FOR, FastLanes-GPU) were never read in full.
5. **The compiler may undo staging.** The CUDA compiler is allowed to move loads above a branch (speculation) or below it. Per-warp counts from `simulate` assume the source order holds. Check with `cuobjdump -sass` or Nsight Compute's memory counters on the GPU. Section 9.9 suggests the compiler does the reverse for the naive kernel: it seems to sink loads into the branch that uses them, so the naive packed kernel runs faster on sorted than on shuffled rows (0.271 vs 0.394 ms on q6v_1f_1pct) although its source reads the same bits in both orders. That would explain why late unpacking gains only 2%.
6. **Bits per warp is a proxy for memory traffic,** not a measurement. A GPU moves memory in 32-byte sectors, so 32 values of 4 bits (16 bytes) still cost one sector. Nsight Compute (`dram__bytes_read.sum`, `lts__t_sectors`) gives the real figure, if counters are allowed (see section 11).
7. **The warp cost model is an estimate.** It assumes rows inside a chunk are in random order. In TPC-H order, an order's line items share an order date, so ship dates are mildly clustered and the measured per-warp bits are lower than the model's (28.6 measured vs. about 31.4 modelled for Q6, payload included, at SF 1). `simulate` gives the exact count; the model only chooses the order.
8. **Encoded predicates and merged tests show no effect on speed** (measured, section 9.9: within 1% in every row order): the C++/CUDA compiler can already fold `delta + base >= const` into `delta >= const - base`, and often turns `lo <= x && x <= hi` into one unsigned comparison. A null result is a valid finding; `cuobjdump -sass` would show the compiler doing it.
9. **Variants hit their target pass rate only approximately** (ties in discrete columns). Use the measured `pass_rate` column.
10. **Values that cross a 64-bit word boundary** are the main source of silent wrong answers. Tests cover every width 0–32 against a separate big-integer packer.
11. **GPU timing:** kernel launches return before the work finishes; `gpu.py` now times with CUDA events. CuPy caches compiled kernels in memory and on disk; `compile_seconds` bypasses it with a unique comment.
12. **Twin timings are not results.** They come from a CPU emulation (sequential, or one OS thread per CUDA thread for kernels with a warp or block reduction). The unpack counts from the twin *are* results.
15. **Staged filters are slower than testing everything at once on unclustered data.** First seen in section 9.8 and confirmed across all 31 queries at SF 10 in section 9.9 (about +13%). The read model counts bits, not the waiting that staging adds. See problem 1.
16. **Clock state changes timings by up to 2.5× on the laptop.** Even with the warm-up, SF 1 suites ran at 1065 vs. 1650 MHz and the same config differed by up to 1.9× between suites (section 9.9). Compare times only within one suite, quote SF 10, and keep the laptop plugged in.
17. **L2 cache:** the GPU has a 36 MiB L2 (measured), and the packed Q6 columns at SF 1 (33 MiB) fit in it. SF 1 packed times grow 11× at SF 10, against 9.6× for plain (section 9.9). Use SF 10 for the main timing results.
18. **Q1 is not memory-bound** (**addressed in code**: `acc=switch`, clang PTX shows no local memory; section 9.10, part 4): it takes the same time at every level and with or without packing (9.1–9.5 ms at SF 10). Likely cause (**hypothesis**): its 36 totals per thread, indexed by a run-time group number, live in local memory. Check with `ptxas -v` (spill and local-memory bytes). A fix would keep per-group totals in shared memory or in registers with a `switch`. Q1 is outside the core scope (GROUP BY), so this is optional.
19. **Constants as kernel arguments cost run time:** 39% slower at SF 10 (section 9.9, part 7), and 49% on Q6 in the levels suite (0.927 vs 0.623 ms). The cache result (E3) must be reported together with this cost.
20. **Clock logging only between suites** (**addressed**: `run_gpu.sh` now writes `gpu_trace.csv` every 0.5 s during the experiments; `packedjit report` summarises the clock while the GPU is busy). `gpu_state.csv` samples nvidia-smi when the GPU is idle, so it mostly shows power state P4. Log continuously during each suite instead (for example `nvidia-smi --query-gpu=... -lms 500` in the background) to see the clock under load.
21. **The bit model ranks queries but not plans** (addressed for the staging decision by `--split warp`; the order search still minimises bits only). Within one query, fewer bits per warp did not mean faster (section 9.9, part 4). The planner's cost needs a term for staging; without it the planner chooses wrongly on unclustered data.
13. **The prototype sorts rows by ship date before everything,** so its stage table is on sorted data. Per-thread counts do not depend on order; per-warp counts do. `packedjit` now covers TPC-H, sorted and shuffled order.
22. ~~Packed kernels look instruction-bound~~ **Refuted at SF 10** (section 9.11): unplanned packed Q6 reaches about 78% of the bandwidth the plain kernel reaches, and `--narrow` saved only 1–5%. At SF 1, where the packed columns fit in L2, `--narrow` saved 8–13%. Bits read per warp stays the right first-order cost at SF 10.
24. **The same Q6 kernel is faster in the levels suite than in the planner suite** (packed Q6: 0.626 vs 0.839 ms in the third run; 0.623 vs 0.967 in the second). Unexplained; possibly clock state, since the planner suite runs first. Compare configurations only within one suite.
26. **Planning cost more than it saved** (section 9.13): up to 363 ms per query, against at most 0.63 ms of kernel time. Fixed in code (`WarpModel`: 0.04–0.5 ms, same plans); confirmed on the GPU machine: at most 1.2 ms (section 9.14). It still pays off on only 4, 11 and 2 of 32 queries (TPC-H, sorted, shuffled).
27. **Sirius's GPU backend failed to install** because DuckDB's built-in HTTP client rejects responses over 100 MiB (section 9.14). Load `httpfs` first; a longer timeout does not help. The second run skipped Sirius for an unrecorded reason, so loading it under WSL is still untested by us.
28. **The DuckDB baseline up to 2026-11-30 was uncompressed** (section 9.13). Both storages are timed now.
25. **The zone-map warp model misjudges TPC-H order** (problem 7) and cost one wrong grouping decision (`q6v_2f_1pct`, regret 1.17, section 9.11).
23. **Static PTX counts are not GPU times.** clang's NVPTX output is before ptxas, and NVRTC's front end is not identical to clang's. Use them for "has local memory / has fewer 64-bit operations", never as speedups.
14. **Cluster nodes may lack internet:** `prepare` downloads DuckDB's TPC-H extension the first time; run it on a login node first.

---

## 11. Environment and machines

- **Development Mac:** Apple Silicon, about 17 GB RAM, Python 3.14 (miniconda), Apple clang 17, git. No NVIDIA GPU, so CUDA cannot run there. A project virtual environment exists at `.venv` (numpy, duckdb, sqlglot, pytest, pandas). There is no `pdftotext` and no `timeout` command. **Homebrew `llvm` (clang 23, with the NVPTX back end) was installed on 2026-11-29** for `tools/ptx_stats.py` and `tests/test_ptx.py`; Apple's clang has no NVPTX target. SF 1 test catalogs in three orders were built in the session's scratch directory (not in the repository).
- **GPU option 1: Adithyan's laptop (used for both GPU runs).** NVIDIA GeForce RTX 5070 Ti **Laptop** GPU, 12 GB (11.9 GiB reported), compute capability 12.0, 46 SMs, 36 MiB L2, 192-bit memory bus, 70 W power cap, driver 615.78, Windows with WSL Ubuntu. **Update (second run):** CUDA 12.8 is now installed at `/usr/local/cuda-12.8`, but the host compiler is GCC 15, which CUDA 12.8 rejects; install `g++-14` and pass `-ccbin g++-14` (section 8). The text below describes the state before the second run. CuPy 14.2.0 brings its own CUDA 12.9 runtime and NVRTC, which compiled every `packedjit` kernel. **Its `nvcc` reported CUDA 12.4**, older than the 12.8 Blackwell needs; this matters only for `prototype/benchmark_gpu.cu` (install 12.8 with the commands in `NEXT_STEPS.md`, or rely on the `-arch=compute_90` PTX fallback in `run_gpu.sh`). A laptop GPU changes clocks with temperature and power; run plugged in. The RTX 5070 Ti is a Blackwell GPU and needs **CUDA 12.8 or newer**. Install the CUDA toolkit from NVIDIA's WSL-Ubuntu instructions, not `apt install nvidia-cuda-toolkit` (Ubuntu's package is older, which is the likely reason `nvcc` failed in November). Then install a CuPy wheel matching the CUDA version, for example `pip install cupy-cuda12x`.
- **GPU option 2: University of Michigan Great Lakes cluster** (facts from ARC's web pages, not verified first-hand):
  - The instructor must request a course account; ARC funds $60.91 per student per semester.
  - Default limit of one GPU in use per student and five for the course. Reserved nodes exist for class GPU jobs of one hour or less.
  - The `gpu` partition lists V100 cards; `spgpu` lists A40 cards. Check with `sinfo`.
  - Nsight Compute counters may be blocked for non-admin users; test on day one.
  - `scripts/greatlakes.sbatch` has placeholder account `CHANGE_ME_class_account`; check `my_accounts`, `sinfo -p gpu,spgpu`, `module spider cuda` first. It runs `prepare`, then `fuzz --backend cuda --count 50 --seed 1`, then `bench --backend cuda --repeats 20`, writing to `results/`. Submit with `sbatch scripts/greatlakes.sbatch`; set the scale factor with `sbatch --export=ALL,SF=10 scripts/greatlakes.sbatch`.
- **Generic GPU fallback baseline:** cuDF (needs Linux or WSL2).

---

## 12. Status by milestone (as of the third GPU run, 2026-11-29, branch `shankhanil`)

| Milestone | Status | Evidence |
|---|---|---|
| M0 Encoder + catalog | Done | Q6 columns 2.78× smaller at SF 1; on the GPU at SF 10, Q6 needs 329 MiB packed vs. 915 MiB plain, Q1 379 vs. 1,602 MiB. |
| M1 Hand-written CUDA Q6, packed and plain | Met by `packedjit`; the prototype benchmark still does not build | The laptop's glibc headers conflict with CUDA 12.8 (section 9.11). |
| M2 Generator | Done | Every query, level and configuration matches DuckDB on the twin and on the GPU at SF 1 and SF 10 (three runs). |
| M3 Planner, 5 rules, unpack counter, ablation | **Done; positive on kernel time, not yet on total time** | Against the naive packed kernel at SF 10: −4% (TPC-H order), −38% (sorted), +0.6% (shuffled); regret 1.02–1.07 (1.00–1.01 with 32-bit). Before the changes of 9.10: +11%, −4%, +18% (9.11). **Planning overhead** cancelled the saving on every query (9.13); reduced on the laptop from up to about 320 ms to 1.1 ms, but still larger than the saving on most queries (9.14). |
| M4 NVRTC + cache, specialization, baselines | Done except Sirius (install cause found and fixed; skipped in the second run, section 9.14) | E3: 30× less total time over 50 queries. Specialization: C 2.7× faster than A on Q6, break-even 55 runs. E2 (kernel time only): ours about 12× faster than DuckDB with 24 threads on a compressed file, 23× on an uncompressed in-memory table (gm over 32 queries); end to end 6.4×, 4.1× and 6.4× faster than the file (TPC-H, sorted, shuffled), on 32 of 32 queries, after the planning fix (9.14). cuDF slower than DuckDB (untuned). |

Against the experiments: E1, E2 (without Sirius), E3, the specialization study, SF 1 and 10, planner vs. best configuration, bit-packing vs. RLE, sorted vs. shuffled, and GPU memory are all measured. Not done: Sirius, SASS and Nsight evidence (inspection failed; counters not permitted), and the stretch items.

**How close to the objectives (judgement).** The research question has a measured answer:
- packing saves 2.2× at SF 10;
- writing the encoding into the code saves 2.7× more on Q6;
- time follows bits read per warp, not per thread;
- warps erase the savings of separate filter tests on unclustered rows. A planner that decides from zone maps when to split, and checks zone maps once per chunk, matches or beats doing nothing on every row order **in kernel time**, and wins by 38% on sorted rows. Counting planning time, it never paid off before the fix of 9.13, and after it pays off on 4, 11 and 2 of 32 queries (9.14).

What remains is the write-up, and optionally the experiments that make the claim more general (section 13).

---

## 13. Next steps, in order

1. **Write the report** from sections 3, 5 and 9.9–9.14. Generate every table with `packedjit report` and build charts from the same CSVs; label every number measured or derived.
   Main figures:
   - the planner before and after, by row order;
   - zone skipping per row against per chunk;
   - time against bits per warp and per thread;
   - regret;
   - Q1 with totals indexed by group against in registers;
   - E2 with GPU memory, end to end and kernel times apart, against both DuckDB storages;
   - **the planner's overhead** (sections 9.13 and 9.14): planning time against kernel time saved, before and after the fix, and the projection that was wrong.

   Report the failed prediction (32-bit at SF 10) and the reason.
2. **Make the tested choices the defaults:** `split="warp"` for the planner, and the chunk zone loop (already the default). Keep `--narrow` optional: it helps when data fits in L2, little at SF 10, and slowed one Q1 configuration by 6%.
3. **Two experiments that would strengthen the claim** (optional fourth GPU run):
   - A clustering sweep: rows sorted, then shuffled within windows of k rows, at several k. It shows where splitting starts to pay and whether the zone-map model tracks it. It would need a new `--order` form.
   - A fixed-policy table: never split, always split, the planner, and the oracle. This can be computed from existing CSVs.
4. **Optionally, fix the TPC-H-order misjudgment** (problem 25) with a finer statistic, for example min/max per 32 rows, so the planner sees within-chunk clustering. That is 32× more zone entries; a stretch item.
5. **Tooling for a fourth run:** `inspect_gpu.sh` now extracts the cubin; Nsight needs the counter permission. The prototype benchmark needs a CUDA toolkit newer than 12.8 (unverified), or drop it (M1 is met).
6. **Sirius:** run the check on the GPU machine (`NEXT_STEPS.md`, section 1) and commit its `sirius_load.txt` whatever it says; if it passes, run `scripts/run_sirius.sh 10`. **Do this first;** the report needs Sirius's numbers, or the recorded reason it could not run (cuDF is then the GPU baseline). The planner overhead is measured (section 9.14).
7. **Reading still owed:** GPU-FOR and FastLanes-GPU in full; the Huang et al. slide-3 figures.

---

## 14. How to work on this project (conventions)

- Check every proposal of work against the midterm deck (sections 3 and 5) and say how it serves the research question.
- Ground claims in the papers in section 4, and give the reason for building each piece.
- Label every number as **measured** (from a saved output), **derived** (calculated from measured numbers) or **unverified** (quoted but not checked).
- Explain things in plain language; the team is new to GPU programming.
- Do not copy code from the reference repositories (no licences). Code references should come from VLDB papers.
- Correctness first: every result is checked against DuckDB before it is timed.
- A negative result (for example, warps erasing a saving, or specialization not paying off) is a valid finding; report it honestly.

---

## 15. Open questions

- What is the final report deadline? It decides whether step 2 of section 13 (the "when not to stage" rule) fits.
- Does `-ccbin g++-14` fix the prototype benchmark build with CUDA 12.8 (section 8)?
- Are Nsight Compute counters allowed on the laptop under WSL? This decides whether bytes read and the memory/compute balance can be measured, or only inferred from SASS. (On Windows the counters usually need "Allow access to the GPU performance counters to all users" in the NVIDIA Control Panel; unverified for WSL.)
- Does Sirius load under WSL on the RTX 5070 Ti Laptop, and why was it skipped in the second run (section 9.14; `io_uring` is enabled there)? (cuDF 26.10 did install and run.)
- Was the laptop plugged in during the second run? The SF 1 suites still ran at different clocks (1065 vs. 1650 MHz).
- Has the Great Lakes course account been requested?
- Do teammates have code or results that are not in this repository?
- Which machine and CUDA version will be used for Sirius?

---

## 16. Files outside the repository (on Shankhanil's Mac, `~/Downloads`)

| File | What it is |
|---|---|
| `DB_MidtermProjectProposal.pdf` / `.pptx` | The midterm deck (11 slides). The current spec. |
| `CSE 584 Project Proposal Generating GPU Kernels with an Encoding-Aware Planner for Bit-Packed Columns.pdf` / `.docx` | The written proposal (three analyses: specialization, planner, unsorted data). |
| `CSE 584 Project Proposal Compressed-Domain Query Compilation for GPUs.pdf` / `.docx` | Earlier written proposal (A/B/C framing). |
| `Midterm Project Proposal and Evaluation Plan.pdf` | Export of the Gemini chat from 2026-11-03: prior-work analysis, metric definitions, the prototype code including the full `benchmark_gpu.cu`, and WSL/nvcc troubleshooting. Its numbers do not all match the real outputs (section 10). |
| `GPU_Compressed_Query_Compilation.pdf` / `.pptx` | A 16-slide explainer deck from October (the `.pptx` failed to open in Keynote; the embedded chart on slide 6 is the first suspect). |
| `DBMS Project Idea.pdf` | The team's original two-page idea. |
| `9_24 CSE 584 Oral Presentation Evaluation Sheet.pdf` | Course grading sheet for presentations. |
| `dbms-midterm-master-notes.pdf` | Midterm notes (contents not reviewed). |

The course's midterm presentation requirements: cover the problem and why it matters, prior work, the new solution or analysis, initial implementation or preliminary results, and the concrete plan (code to write, experiments to run, analysis to do). Eight minutes, preferably with every team member presenting their own contribution.
