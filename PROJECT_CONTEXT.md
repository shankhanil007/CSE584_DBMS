# Project context: Encoding-aware GPU kernels for bit-packed columns

**Read this file first.** It is the single, complete briefing for anyone (a person or an AI assistant) picking up this project. It was written on 2026-11-29 and supersedes [HANDOFF.md](HANDOFF.md), which is the older October 2026 plan and is kept for history. Where the two differ, this file wins.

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
  .gitignore                .venv, __pycache__, *.egg-info, .pytest_cache, data/, results/, .DS_Store, *.bin
  docs/Project_Idea_Recap.pdf   one-page October summary of the idea (A/B/C framing)
  packedjit/                the query compiler and planner (the main system)
  tests/                    pytest suite (260 tests pass, about 70 s)
  prototype/                midterm planner prototype, its outputs, and benchmark_gpu.cu (was cse584_initial_results/)
  scripts/run_gpu.sh        everything to run on a GPU machine, in order
  scripts/greatlakes.sbatch Slurm job that runs run_gpu.sh on Great Lakes (UNTESTED)
  tools/cuda_stub/          minimal CUDA declarations so clang can type-check CUDA without the SDK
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
| `planner.py` | The encoding-aware planner (section 7). `make_plan` turns the WHERE clause into ordered range stages plus a residual; `simulate` counts exactly what a kernel reads, per thread and per warp; `describe` prints a plan. |
| `codegen.py` | Generate the kernel source. `LEVELS = ("P", "A", "C")`, `PLANS = ("off", "sql", "selectivity", "rank", "warp")`. `Options` holds level, encoded predicates, late unpacking, const-args, `local_limit = 64`, plan, merge_ranges, zone_skip, count_unpacks. `Kernel.signature` hashes the code without comment lines (the cache key). |
| `twin.py` | Compile the generated CUDA source as ordinary C++ (clang/gcc) through a shim that defines `__global__`, `blockIdx`, `threadIdx`, `gridDim`, `blockDim`, `atomicAdd`, and run it through `ctypes`. `compile_seconds` times a fresh compile. Tests the generated code without a GPU. |
| `numpy_ref.py` | Independent reference executor that does not use the code generator. |
| `gpu.py` | CuPy runtime: NVRTC compile, in-memory cache keyed by `Kernel.signature`, device transfer (cached per catalog and layout), launch, CUDA-event timing, unpack counters. Block size 256 (must be a multiple of 32), grid at most 4096, NVRTC option `--std=c++14`. `compile_seconds()` adds a unique comment to force a fresh compile. **Tested only against `tests/fake_cupy.py`; never run on a GPU.** |
| `result.py` | Turn raw accumulators into result rows; compare rows with DuckDB. |
| `engine.py` | `run_query` (SQL in, rows out) and `run_kernel` (a generated kernel on `twin` or `cuda`, with optional counters). |
| `fuzz.py` | Random-query tester: each random query runs on 15 configurations (10 from October plus 5 planner configurations) and is compared with DuckDB. Queries refused for overflow are skipped and redrawn. |
| `variants.py` | Q6 variants for E1: 1–5 range filters over shipdate, discount, quantity, tax and partkey, target pass rates 1%–90%, ranges cut from data quantiles, reproducible by seed. |
| `bench.py` | Suites `levels`, `planner` (E1) and `cache` (E3). Planner and levels records carry exact unpack counts from `planner.simulate`. |
| `queries.py` | TPC-H Q6 and Q1 in standard SQL. |
| `cli.py` | Command line `packedjit` with subcommands `prepare`, `info`, `query`, `show-code`, `plan`, `variants`, `fuzz`, `bench`. |

### Tests

| File | Covers |
|---|---|
| `test_bitpack.py`, `test_catalog.py`, `test_sqlfront.py` | Packing at every width, catalog layouts, zone maps, row orders, SQL binding, the overflow guard. |
| `test_kernels.py` | Every level and October flag on the twin against DuckDB; synthetic awkward encodings. |
| `test_planner.py` | Plans, orders, residuals, catalog-proven filters, staged code shape, merged tests, zone checks, const-args shape stability, planned kernels vs DuckDB at every level and order, kernel counters = simulation, simulation = the midterm prototype's method, sorted-data savings. |
| `test_gpu_runtime.py` | `gpu.py` against `fake_cupy.py`: Q1/Q6 answers, counters across repeats, device caching, scalar sizes, bench suites on the `cuda` backend. |
| `test_cuda_syntax.py` | Generated kernels and `prototype/benchmark_gpu.cu` type-check as CUDA with clang (skipped if clang lacks CUDA support). |
| `test_tools.py` | Fuzzer, all three bench suites, Q6 variants, the CLI. |

260 tests, all passing on the Mac on 2026-11-29. Fixtures: TPC-H SF 0.01 with 256-row chunks, in TPC-H order and sorted by `l_shipdate`. A C++ compiler is needed for the twin.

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
packedjit bench --data data/sf0.1 --suite levels|planner|cache [--variants] [--count 20] \
    [--backend twin|cuda] [--queries q6 q1] [--repeats 5] [--out file.csv]
```

`query` and `show-code` take `--tpch {q1,q6}` or `--sql`, `--level {P,A,C}` (default C), `--encoded`, `--late`, `--const-args`, `--layout {uniform,chunked}` (level A only), `--plan {off,sql,selectivity,rank,warp}`, `--merge`, `--zone`. `query` also takes `--backend`, `--check` (compare with DuckDB) and `--count` (print per-column unpack counts from the kernel). `plan` prints the chosen plan, estimated vs. actual pass rate per stage, and the exact per-thread and per-warp reads of every order.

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
- Grid-stride loop. Each thread keeps private accumulators and adds them to the result once at the end with `atomicAdd` on `unsigned long long`.
- GROUP BY: each thread keeps a private array (groups × aggregates) when it has at most 64 entries, and falls back to per-row atomics for more. A per-group count records which groups exist. Group id is a dense index computed from the codes. Group value ranges (minimum and count per GROUP BY column) are written into the source at every level, including A, so a level A kernel is not fully independent of the data.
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
3. **CUDA** (CuPy + NVRTC on a real GPU; tested only against `tests/fake_cupy.py`).

Every result is checked against DuckDB. Q6 and Q1 match DuckDB at every level, flag and planner combination at scale factor 0.01 (tests) and 1 (by hand, 2026-11-29), in TPC-H, sorted and shuffled row order. Random queries at SF 1 (24 queries × 15 configurations) also match.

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

**`benchmark_gpu.cu`.** Build and run from `prototype/` after the two Python scripts: `nvcc -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu && ./benchmark_gpu` (`scripts/run_gpu.sh` does this). Seven kernels: (1) plain int32; (2) naive packed, widths at run time; (3) naive packed, widths as compile-time constants; (4) staged reverse order quantity > discount > shipdate; (5) staged selectivity order, run-time widths; (6) staged cost order discount > quantity > shipdate; (7) staged selectivity order, constants. Kernels 2–7 run on sorted and on shuffled rows. Comparisons: 2 vs 3 and 5 vs 7 isolate specialization; 5 vs 6 tests per-thread vs per-warp ordering. It then counts the warps that read `l_extendedprice` on both row orders (prediction: 15.0% sorted, 45.8% shuffled). Changes on 2026-11-29: the warp vote no longer runs inside timed launches (it biased kernel 7); 64-bit thread index; launch errors checked; kernels 3 and 6 added; both row orders. It type-checks as CUDA with clang on the Mac (host and device), but **has never been compiled by nvcc or run on a GPU. No GPU timing exists for this project.**

---

## 9. All results so far

Every number here is labeled **measured** (from a recorded output) or **derived** (calculated from measured numbers). No GPU timing exists. Sections 9.1–9.6 are the midterm numbers; 9.7 is from `packedjit` on 2026-11-29 and reproduces them.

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

---

## 10. Known problems, discrepancies and pitfalls

Fixed on 2026-11-29 (kept here so the history is clear):

- ~~Two codebases that do not connect.~~ The planner is now `packedjit/planner.py`, wired into the generator; the prototype is kept in `prototype/` as a record and a cross-check.
- ~~Rule ① orders by selectivity only.~~ Four orders now, including per-thread cost (`rank`) and per-warp cost from zone maps (`warp`).
- ~~Rules ② and ⑤ not implemented; no per-chunk min/max.~~ `--merge` and `--zone`; zone maps are stored per column.
- ~~No unpack counter.~~ `--count` in the kernel, and `planner.simulate` for exact per-thread and per-warp counts.
- ~~Q1 overflow at SF 10 unchecked.~~ The binder bounds every sum from catalog min/max: Q1 fits up to about 81 million rows (SF 13), so SF 10 is safe. Queries that could overflow are refused (`OverflowRisk`) instead of wrapping. Random queries at SF 1 found one such case (a sum over `l_orderkey` products), which every backend had computed wrongly in the same way.
- ~~The kernel cache key included comments,~~ so two queries differing only in constants never shared a compiled kernel even with `--const-args`. `Kernel.signature` now ignores comment lines.
- ~~The prototype benchmark ran its warp vote inside timed launches.~~ Now only when counting.

Still open:

1. **Nothing has run on a GPU.** Every timing is missing. `gpu.py` is tested against a stand-in, and the CUDA text type-checks with clang, but CuPy, NVRTC and the GPU are untested.
2. **The Gemini chat's numbers differ from the real outputs.** It says 247,942 rows pass stage 2 (real: 248,078), reverse order 9,630,493 values (real: 9,626,446), planner 7,272,772 (real: 7,272,908), and "45.9% of warps skip price" (real: 45.8% of shuffled warps *read* price). Use only recorded outputs.
3. **Compile-time figures disagree:** 80–120 ms per NVRTC call (October handoff, citing the CUDA Multiverse paper), 75–135 ms (written proposal), 15–40 ms (Gemini chat). Measure it ourselves (`bench --suite cache` and `compile_ms`).
4. **Not checked against the papers:** the Huang et al. figures on deck slide 3 (Q19 at SF 300: 65.3 vs. 17.5 GiB; Q1 and Q17 fit only when compressed). The two closest papers (GPU-FOR, FastLanes-GPU) were never read in full.
5. **The compiler may undo staging.** The CUDA compiler is allowed to move loads above a branch (speculation) or below it. Per-warp counts from `simulate` assume the source order holds. Check with `cuobjdump -sass` or Nsight Compute's memory counters on the GPU.
6. **Bits per warp is a proxy for memory traffic,** not a measurement. A GPU moves memory in 32-byte sectors, so 32 values of 4 bits (16 bytes) still cost one sector. Nsight Compute (`dram__bytes_read.sum`, `lts__t_sectors`) gives the real figure, if counters are allowed (see section 11).
7. **The warp cost model is an estimate.** It assumes rows inside a chunk are in random order. In TPC-H order, an order's line items share an order date, so ship dates are mildly clustered and the measured per-warp bits are lower than the model's (28.6 measured vs. about 31.4 modelled for Q6, payload included, at SF 1). `simulate` gives the exact count; the model only chooses the order.
8. **Encoded predicates and merged tests may show little effect on speed:** the C++/CUDA compiler can already fold `delta + base >= const` into `delta >= const - base`, and often turns `lo <= x && x <= hi` into one unsigned comparison. A null result is a valid finding.
9. **Variants hit their target pass rate only approximately** (ties in discrete columns). Use the measured `pass_rate` column.
10. **Values that cross a 64-bit word boundary** are the main source of silent wrong answers. Tests cover every width 0–32 against a separate big-integer packer.
11. **GPU timing:** kernel launches return before the work finishes; `gpu.py` now times with CUDA events. CuPy caches compiled kernels in memory and on disk; `compile_seconds` bypasses it with a unique comment.
12. **Twin timings are not results.** They come from a sequential CPU loop. The unpack counts from the twin *are* results.
13. **The prototype sorts rows by ship date before everything,** so its stage table is on sorted data. Per-thread counts do not depend on order; per-warp counts do. `packedjit` now covers TPC-H, sorted and shuffled order.
14. **Cluster nodes may lack internet:** `prepare` downloads DuckDB's TPC-H extension the first time; run it on a login node first.

---

## 11. Environment and machines

- **Development Mac:** Apple Silicon, about 17 GB RAM, Python 3.14 (miniconda), Apple clang 17, git. No NVIDIA GPU, so CUDA cannot run there. A project virtual environment exists at `.venv` (numpy, duckdb, sqlglot, pytest). There is no `pdftotext` and no `timeout` command.
- **GPU option 1: Adithyan's laptop.** RTX 5070 Ti (believed to have 12 GB; confirm), Windows with WSL Ubuntu. **On 2026-11-29 its `nvcc` reported CUDA 12.4**, older than the 12.8 Blackwell needs: install 12.8 (commands in `NEXT_STEPS.md`) or rely on PTX fallbacks (`run_gpu.sh` retries the prototype build with `-arch=compute_90`). The RTX 5070 Ti is a Blackwell GPU and needs **CUDA 12.8 or newer**. Install the CUDA toolkit from NVIDIA's WSL-Ubuntu instructions, not `apt install nvidia-cuda-toolkit` (Ubuntu's package is older, which is the likely reason `nvcc` failed in November). Then install a CuPy wheel matching the CUDA version, for example `pip install cupy-cuda12x`.
- **GPU option 2: University of Michigan Great Lakes cluster** (facts from ARC's web pages, not verified first-hand):
  - The instructor must request a course account; ARC funds $60.91 per student per semester.
  - Default limit of one GPU in use per student and five for the course. Reserved nodes exist for class GPU jobs of one hour or less.
  - The `gpu` partition lists V100 cards; `spgpu` lists A40 cards. Check with `sinfo`.
  - Nsight Compute counters may be blocked for non-admin users; test on day one.
  - `scripts/greatlakes.sbatch` has placeholder account `CHANGE_ME_class_account`; check `my_accounts`, `sinfo -p gpu,spgpu`, `module spider cuda` first. It runs `prepare`, then `fuzz --backend cuda --count 50 --seed 1`, then `bench --backend cuda --repeats 20`, writing to `results/`. Submit with `sbatch scripts/greatlakes.sbatch`; set the scale factor with `sbatch --export=ALL,SF=10 scripts/greatlakes.sbatch`.
- **Generic GPU fallback baseline:** cuDF (needs Linux or WSL2).

---

## 12. Status by milestone (as of 2026-11-29, branch `shankhanil`)

| Milestone | Status | Evidence |
|---|---|---|
| M0 Encoder + catalog | Done | Q6 columns 2.78× smaller at SF 1; all 15 columns 3.7× smaller at SF 0.1. Zone maps and row orders added. |
| M1 Hand-written CUDA Q6, packed and plain | Code ready, not run | `prototype/benchmark_gpu.cu` (7 kernels, two row orders) type-checks; never compiled by nvcc. M1 can also be met by `packedjit` kernels (`--level P` and `--level C`). |
| M2 Generator | Done on CPU | Generates Q6, Q1, Q6 variants and random queries at levels P, A, C; matches DuckDB on the twin at SF 0.01 and 1. Type-checks as CUDA. Not run on a GPU. |
| M3 Planner, 5 rules, unpack counter | Done on CPU | All five rules with flags, four orders, residual predicates, catalog clipping, kernel counters, exact per-thread/per-warp simulation. Ablation suite `bench --suite planner`. Hardware-independent results at SF 1 in section 9.7. Needs GPU timings. |
| M4 Baselines, NVRTC + cache, specialization | Harness ready | `bench --suite cache` (E3) and `--suite levels` / level A vs C in the planner suite (specialization) run on the twin and against the CuPy stand-in. Sirius not set up; no GPU numbers. |

The remaining work is almost entirely on a GPU machine (section 13).

---

## 13. Next steps, in order

1. **Run `scripts/run_gpu.sh 1` on the GPU machine** (Adithyan's RTX 5070 Ti, or Great Lakes via `sbatch scripts/greatlakes.sbatch`):
   ```sh
   nvidia-smi && nvcc --version                 # CUDA 12.8+ for the RTX 5070 Ti
   git clone https://github.com/shankhanil007/CSE584_DBMS.git && cd CSE584_DBMS && git checkout shankhanil
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e '.[dev]' cupy-cuda12x
   scripts/run_gpu.sh 1
   git add -f results/gpu-*/ && git commit -m "GPU results SF 1" && git push
   ```
   It stops at the first answer that differs from DuckDB. If it stops in step 3, the problem is in `gpu.py` or CuPy/NVRTC (the kernel text is already tested); fix and rerun. Then `scripts/run_gpu.sh 10`.
2. **Check the compiler kept the staging:** `cuobjdump -sass` on a planned kernel (or Nsight Compute memory counters for naive vs. planned Q6). See problem 5.
3. **Nsight Compute** (if counters are allowed): `dram__bytes_read.sum` for naive, `rank` and `warp` orders on TPC-H, sorted and shuffled data, to turn bits-per-warp into measured bytes.
4. **E2 baselines:** DuckDB timings on the same queries (CPU), and Sirius if it installs on the GPU (else cuDF).
5. **Analysis for the report:** per-thread vs. per-warp savings by row order; planner order vs. the best order found by trying all (the "hand-tuned" comparison; tool: `packedjit regret`, added 2026-11-29 by Jaya); level A vs. C and the compile-time break-even (`bench.break_even_runs`); cache hits and total time (E3).
6. **Stretch:** skewed or stale statistics (stale min/max and stale zone maps: `packedjit regret --drift` / `--stats`; skewed data still to do), level B, dictionary columns in the core experiments, a second GPU model.
7. **Report:** use only numbers from saved outputs, each labeled measured or derived.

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

- Did `benchmark_gpu.cu` ever compile and run on Adithyan's laptop, and is there saved output? (The extended version in `prototype/` supersedes it either way.)
- What is the final report deadline?
- Does the RTX 5070 Ti have 12 GB or 16 GB of memory?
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
