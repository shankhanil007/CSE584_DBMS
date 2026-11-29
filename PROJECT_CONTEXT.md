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
8. The midterm planner prototype (`cse584_initial_results/`)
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
  .gitignore                .venv, __pycache__, *.egg-info, .pytest_cache, data/, results/, .DS_Store
  docs/Project_Idea_Recap.pdf   one-page October summary of the idea (A/B/C framing)
  scripts/greatlakes.sbatch     Slurm job for the Great Lakes cluster (UNTESTED)
  packedjit/                the query compiler (October code, the main system)
  tests/                    pytest suite (194 tests pass, about 30-40 s)
  cse584_initial_results/   standalone planner prototype from the midterm, plus its outputs
```

### `packedjit/` file by file

| File | Role |
|---|---|
| `bitpack.py` | Pack and unpack integers of 0 to 32 bits into 64-bit words (NumPy). |
| `encoder.py` | Choose base (minimum) and bit width per column or per chunk; build sorted dictionaries for low-cardinality strings. |
| `catalog.py` | Encoded columns on disk: `catalog.json` plus `.npy` files. Per-column min and max. `DEFAULT_CHUNK_SHIFT = 10` (1024 rows per chunk). |
| `data.py` | Generate TPC-H with DuckDB (`CALL dbgen(sf=...)`) and export `lineitem` as integers. `l_comment` is skipped. |
| `sqlfront.py` | Parse SQL with sqlglot, bind to the catalog, fold constants, track decimal scale. |
| `codegen.py` | Generate the kernel source. `LEVELS = ("P", "A", "C")`. `Options` holds level, encoded predicates, late unpacking, const-args, `local_limit = 64`. |
| `twin.py` | Compile the generated CUDA source as ordinary C++ (clang/gcc) through a shim that defines `__global__`, `blockIdx`, `threadIdx`, `gridDim`, `blockDim`, `atomicAdd`, and run it through `ctypes`. Tests the generated code without a GPU. |
| `numpy_ref.py` | Independent reference executor that does not use the code generator. |
| `gpu.py` | CuPy runtime: NVRTC compile, in-memory cache keyed by source text, device transfer, launch, timing. Block size 256, grid at most 4096, NVRTC option `--std=c++14`. `compile_seconds()` adds a unique comment to force a fresh compile. **Never run.** |
| `result.py` | Turn raw accumulators into result rows; compare rows with DuckDB. |
| `engine.py` | Run one query on a chosen backend: `numpy`, `twin` or `cuda`. |
| `fuzz.py` | Random-query tester: each random query runs on 10 configurations and is compared with DuckDB. |
| `bench.py` | Experiment matrix; writes CSV columns `query, backend, config, level, layout, encoded_predicates, late_unpack, const_args, rows, codegen_ms, compile_ms, run_ms_min, run_ms_median, repeats, data_bytes, signature, correct`. Twin timings are not results. |
| `queries.py` | TPC-H Q6 and Q1 in standard SQL. |
| `cli.py` | Command line `packedjit` with subcommands `prepare`, `info`, `query`, `show-code`, `fuzz`, `bench`. |

### Tests

`tests/test_bitpack.py`, `test_catalog.py`, `test_sqlfront.py`, `test_kernels.py`, `test_tools.py`, plus `conftest.py`. Many tests are parametrized; the total is 194 and all pass (last run 2026-11-28 on the Mac). They need a C++ compiler for the twin.

### Command line

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest

packedjit prepare --sf 0.1 --out data/sf0.1     # generate TPC-H lineitem and encode it (--chunk-shift N)
packedjit info --data data/sf0.1                # widths, bases and sizes per column
packedjit query --data data/sf0.1 --tpch q6 --check
packedjit query --data data/sf0.1 --check --sql \
    "select l_shipmode, count(*) from lineitem where l_tax < 0.05 group by l_shipmode"
packedjit show-code --data data/sf0.1 --tpch q6 --level C --encoded --late
packedjit fuzz --data data/sf0.1 --count 50 [--seed N] [--backend twin|numpy|cuda]
packedjit bench --data data/sf0.1 --out results.csv [--backend twin|cuda] [--queries q6 q1] [--repeats 5]
```

`query` and `show-code` take `--tpch {q1,q6}` or `--sql`, `--level {P,A,C}` (default C), `--encoded`, `--late`, `--const-args`, `--layout {uniform,chunked}` (level A only). `query` also takes `--backend` and `--check` (compare with DuckDB).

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

### Kernel structure

- One fused kernel per query (`extern "C"`, found by name): unpack, filter, aggregate in one loop.
- Grid-stride loop. Each thread keeps private accumulators and adds them to the result once at the end with `atomicAdd` on `unsigned long long`.
- GROUP BY: each thread keeps a private array (groups × aggregates) when it has at most 64 entries, and falls back to per-row atomics for more. A per-group count records which groups exist. Group id is a dense index computed from the codes. Group value ranges (minimum and count per GROUP BY column) are written into the source at every level, including A, so a level A kernel is not fully independent of the data.
- ORDER BY is applied on the host to the small result.

**Important limitation for the planner:** with `--late`, the current generator unpacks *all* filter columns first and then tests the whole predicate as one `&&` expression. It does not unpack and test one filter at a time, so filter ordering (rule ①) cannot save unpacking work in generated kernels yet. See section 13.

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
3. **CUDA** (CuPy + NVRTC on a real GPU; untested).

Every result is checked against DuckDB. Q6 and Q1 match DuckDB at every level and flag combination at scale factors 0.01 and 0.1 on the twin.

---

## 8. The midterm planner prototype (`cse584_initial_results/`)

Written around 2026-11-03 for the midterm, with help from a Gemini chat. It is standalone and does not use `packedjit`.

| File | Role |
|---|---|
| `planner_and_packer.py` | Generates TPC-H SF 1 with DuckDB, extracts 4 Q6 columns as integers, **sorts all rows by `l_shipdate`**, builds a catalog (min, max, base, bit width), runs `EncodingAwarePlanner` on Q6, counts unpacked values, compares bit-packing with run-length encoding on sorted and shuffled rows, writes `.bin` column files (plain, packed, shuffled-packed; not committed) and `generated_q6_constants.cuh`. |
| `verify_prototype.py` | Checks the outputs: (A) Q6 revenue equals DuckDB's own SQL answer; (B) every packed `.bin` decodes back to the original; (C) thread-level vs. warp-level unpack work, sorted vs. shuffled. Run it after `planner_and_packer.py` in the same folder. |
| `generated_q6_constants.cuh` | Constants for the CUDA benchmark: row count, expected revenue, and per column bit width, base and encoded bounds. |
| `output_planner.txt`, `output_verify.txt` | The recorded console output of the two scripts. **These are the trustworthy numbers.** |

How the prototype planner works:

- `RangePredicate(col, lower_incl, upper_incl)`. Q6 becomes shipdate [8766, 99999] and [0, 9130], discount [5, 7], quantity [1, 23].
- **Merge:** two ranges on the same column are intersected into one `[lo, hi]` range (shipdate becomes [8766, 9130]). This is still two comparisons; it is not rule ②'s single unsigned test.
- **Estimate selectivity** from min/max, assuming a uniform spread: overlap / (max − min + 1).
- **Encoded bounds:** `lo - base`, `hi - base`, clipped to [0, 2^width − 1] (rule ③).
- **Order:** sort filters by estimated selectivity, ascending (rule ①, but selectivity only, no cost).
- **Lazy payloads:** payload columns that are not filter columns are unpacked only after all filters (rule ④).

**`benchmark_gpu.cu` is at the repository root** (added 2026-11-29; the same source as in the Gemini chat PDF, pages 14–18). Slide 8 of the deck shows excerpts from it. It `#include`s `generated_q6_constants.cuh` and reads the `.bin` files that `planner_and_packer.py` writes into its working folder, so to build it, put it next to those files (for example, copy it into `cse584_initial_results/` after running the two Python scripts there) and run `nvcc -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu && ./benchmark_gpu`. It has six variants: plain; naive packed (eager unpack); reverse filter order; planner order with run-time metadata; planner order with compile-time constants (sorted data); the same on shuffled data. It counted warps reading the payload with `__ballot_sync`, timed 5 warm-ups and 25 runs, and reported the median. It was never confirmed to have compiled or run: the Gemini chat ends with `nvcc` installation problems on WSL Ubuntu. **No GPU timing has been recorded for this project.** M1 can instead be met with `packedjit`'s generated kernels (section 13).

---

## 9. All results so far

Every number here is labeled **measured** (from a recorded output) or **derived** (calculated from measured numbers). No GPU timing exists.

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

## 10. Known problems, discrepancies and pitfalls

1. **Two codebases that do not connect.** `packedjit` has the SQL front end, generator, twin and tests but no planner. `cse584_initial_results` has the planner but only for Q6 with hard-coded predicates. The deck's pipeline (slide 6) is the two combined.
2. **The Gemini chat's numbers differ from the real outputs.** It says 247,942 rows pass stage 2 (real: 248,078), reverse order 9,630,493 values (real: 9,626,446), planner 7,272,772 (real: 7,272,908), and "45.9% of warps skip price" (real: 45.8% of shuffled warps *read* price). Use only the `.txt` outputs.
3. **Rule ① in code orders by selectivity only,** not by cost or warp-level cost as slide 7 says (section 9.6).
4. **Rule ② (one unsigned test) and rule ⑤ (block skip) are not implemented anywhere.** The catalog has per-column min/max but no per-chunk min/max.
5. **No unpack counter** exists in `packedjit` (needed for M3 and E1).
6. **Compile-time figures disagree:** 80–120 ms per NVRTC call (October handoff, citing the CUDA Multiverse paper), 75–135 ms (written proposal), 15–40 ms (Gemini chat). Measure it ourselves.
7. **Not checked against the papers:** the Huang et al. figures on deck slide 3 (Q19 at SF 300: 65.3 vs. 17.5 GiB; Q1 and Q17 fit only when compressed). The two closest papers (GPU-FOR, FastLanes-GPU) were never read in full; prior-work checks so far were abstracts and key sections.
8. **Zone maps on TPC-H row order:** `dbgen` writes lineitem in order-key order and order dates are random per order, so shipdate is not clustered. Rule ⑤ will skip almost nothing in TPC-H's own order and should help only on sorted data. E1 already plans both orders.
9. **Encoded predicates may show little effect:** with level C, the C++ compiler can already fold `delta + base >= const` into `delta >= const - base`. Similarly, compilers often turn `lo <= x && x <= hi` into one unsigned comparison, so rule ② may show a small effect. A null result is still a valid finding.
10. **Values that cross a 64-bit word boundary** are the main source of silent wrong answers. Tests cover every width 0–32 against a separate big-integer packer.
11. **Q1 overflow:** `sum_charge` multiplies three scaled integers (scale 6). It is expected to fit in 64 bits at SF 10 but has not been tried. Check before reporting SF 10.
12. **GPU timing:** kernel launches return before the work finishes; synchronize before stopping a timer. CuPy caches compiled kernels in memory and on disk; bypass the cache when measuring compile time (`gpu.py` does this with a unique comment).
13. **Twin timings are not results.** They come from a sequential CPU loop.
14. **Prototype sorts rows by shipdate before everything,** so its stage table is on sorted data. Per-thread counts do not depend on order; warp counts do. The prototype never measured TPC-H's own row order.

---

## 11. Environment and machines

- **Development Mac:** Apple Silicon, about 17 GB RAM, Python 3.14 (miniconda), Apple clang 17, git. No NVIDIA GPU, so CUDA cannot run there. A project virtual environment exists at `.venv` (numpy, duckdb, sqlglot, pytest). There is no `pdftotext` and no `timeout` command.
- **GPU option 1: Adithyan's laptop.** RTX 5070 Ti (believed to have 12 GB; confirm), Windows with WSL Ubuntu. The RTX 5070 Ti is a Blackwell GPU and needs **CUDA 12.8 or newer**. Install the CUDA toolkit from NVIDIA's WSL-Ubuntu instructions, not `apt install nvidia-cuda-toolkit` (Ubuntu's package is older, which is the likely reason `nvcc` failed in November). Then install a CuPy wheel matching the CUDA version, for example `pip install cupy-cuda12x`.
- **GPU option 2: University of Michigan Great Lakes cluster** (facts from ARC's web pages, not verified first-hand):
  - The instructor must request a course account; ARC funds $60.91 per student per semester.
  - Default limit of one GPU in use per student and five for the course. Reserved nodes exist for class GPU jobs of one hour or less.
  - The `gpu` partition lists V100 cards; `spgpu` lists A40 cards. Check with `sinfo`.
  - Nsight Compute counters may be blocked for non-admin users; test on day one.
  - `scripts/greatlakes.sbatch` has placeholder account `CHANGE_ME_class_account`; check `my_accounts`, `sinfo -p gpu,spgpu`, `module spider cuda` first. It runs `prepare`, then `fuzz --backend cuda --count 50 --seed 1`, then `bench --backend cuda --repeats 20`, writing to `results/`. Submit with `sbatch scripts/greatlakes.sbatch`; set the scale factor with `sbatch --export=ALL,SF=10 scripts/greatlakes.sbatch`.
- **Generic GPU fallback baseline:** cuDF (needs Linux or WSL2).

---

## 12. Status by milestone (as of 2026-11-29)

| Milestone | Status | Evidence |
|---|---|---|
| M0 Encoder + catalog | Done | `packedjit` encoder and catalog; Q6 columns 2.78× smaller at SF 1; all 15 columns 3.7× smaller at SF 0.1. |
| M1 Hand-written CUDA Q6, packed and plain | Code exists, never run | `benchmark_gpu.cu` (repository root) has never been confirmed to compile or run. M1 can also be met with `packedjit` kernels. |
| M2 Generator | Mostly done, CPU only | `codegen.py` generates Q6 and Q1 kernels matching DuckDB on the twin; never run on a GPU. |
| M3 Planner, 5 rules, unpack counter | About 40% | Rules ①, ③, ④ in the standalone prototype; ③ and ④ also in `packedjit` (`--encoded`, `--late`). Rules ②, ⑤, staged per-filter code generation, the counter, and the planner inside `packedjit` are missing. |
| M4 Baselines, NVRTC + cache, specialization | Not started | `gpu.py` has a cache but has never run; Sirius not set up. Levels A and C exist for the specialization study. |

Against the deck's schedule (week 3 = M3), the repository is behind, mainly because the code has never run on a GPU. Teammates may have work that is not in this repository; ask.

---

## 13. Next steps, in order

1. **Bring up the GPU (unblocks everything).** On the GPU machine:
   ```sh
   nvidia-smi && nvcc --version                 # CUDA 12.8+ for the RTX 5070 Ti
   git clone https://github.com/shankhanil007/CSE584_DBMS.git && cd CSE584_DBMS
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e '.[dev]' && pip install cupy-cuda12x
   pytest                                       # expect 194 passed
   packedjit prepare --sf 1 --out data/sf1
   packedjit query --data data/sf1 --tpch q6 --backend cuda --check --level P                   # plain
   packedjit query --data data/sf1 --tpch q6 --backend cuda --check --level C --encoded --late  # packed
   packedjit fuzz  --data data/sf1 --backend cuda --count 50
   packedjit bench --data data/sf1 --backend cuda --out results/sf1.csv
   ```
   Matching DuckDB on plain and packed Q6 completes M1. `gpu.py` has never run, so expect to fix it; the kernel source is the same text the twin already tests. Commit the CSV (it is ignored by default in `results/`; force-add it or store it elsewhere).
   Also run `benchmark_gpu.cu` (section 8) as a small nvcc-only check and save its output next to the other prototype outputs.
2. **Merge the planner into `packedjit`** as `packedjit/planner.py`, between the binder (`sqlfront.py`) and `codegen.py`, working on any Q6-shaped bound query rather than hard-coded predicates. This gives one pipeline as on slide 6.
3. **Staged filter code generation.** Emit one nested `if` per filter, in the planner's order, unpacking each column just before its test. Without this, rule ① cannot save anything in generated kernels.
4. **Unpack counter flag.** Count unpacks per thread and per warp (warp vote with `__ballot_sync`). E1 needs "bits read per row and per warp", and it gives hardware-independent numbers even when GPU time is scarce.
5. **Cost-aware rule ①.** Rank filters by (1 − pass rate) / bit width (per-thread mode) and add a warp-aware mode using 1 − (1 − p)^32. Choose the mode from whether rows are clustered. Cite Hellerstein for the rank, and Funke & Teubner and Paul et al. for divergence.
6. **Rule ⑤, block skip.** Store min/max per chunk (the encoder already has a chunked layout) and skip whole blocks that cannot pass. Expect a benefit only on sorted data. Cite Moerkotte 1998.
7. **Rule ②, one unsigned range test.** Cheap to add; expect a small effect.
8. **On/off flags for all five rules,** then the experiments:
   - **E1:** a Q6-variant generator (1–5 filters, 1–90% pass rate; build on `fuzz.py`), each rule on/off, TPC-H order and sorted, SF 1 and 10. Compare no optimizations, planner-chosen and hand-tuned.
   - **E2:** our kernel packed and plain vs. Sirius vs. DuckDB; query time and GPU memory. Check early that Sirius installs on the available GPU; fall back to cuDF.
   - **E3:** repeated queries with and without the kernel cache; compile time, cache hits, break-even runs. Use `--const-args`.
   - **Specialization (M4):** level A vs. level C run time and compile time.
9. **Stretch:** skewed or stale statistics (planner regret), dictionary encoding in the core experiments, level B, per-chunk widths, Nsight Compute counters, a second GPU model.
10. **Report:** use only numbers from saved outputs, each labeled measured or derived.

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

- Did `benchmark_gpu.cu` ever compile and run on Adithyan's laptop, and is there saved output?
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
