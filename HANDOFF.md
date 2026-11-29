# Handoff: compressed-domain query compilation for GPUs

> **Superseded.** This is the October 2026 plan, kept for history. The current, complete briefing is [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

This file carries a project over from an earlier Claude session so a new session can continue the work. It was written on 2026-10-08 and updated the same day after a first implementation session. **Code now exists for everything except a tested GPU path; see section 9 for the exact status.** Section 4 was written as a plan before any code; where the code differs, section 9 says so.

## 1. What the project is

A course project for CSE 584 (Advanced Database Management Systems, University of Michigan, Fall 2026). Team of three. Five to six weeks. The team is new to GPU programming and prefers plain explanations.

**One sentence:** build a query compiler that generates fused GPU kernels operating directly on lightweight-compressed columns, and use it to measure whether specializing those kernels to each column's encoding is worth its compile cost.

**The problem.** GPUs scan data fast but have little memory. Lightweight compression (bit-packing, frame of reference, dictionary) fits more data in GPU memory, but the data must be unpacked to be used. Existing systems either generate kernels automatically on uncompressed columns, or unpack inside hand-written kernels. We found none that generates kernels reading compressed columns.

**The research question.** When a generated kernel reads packed columns, how much is gained by knowing the encoding at code-generation time, compared with a generic decoder, and at what compile cost?

## 2. The experiment: three unpacking styles

Same data, same query, same GPU. Only the unpacking style changes.

| Level | How the kernel unpacks | Represents |
|---|---|---|
| A | Reads bit width and base from metadata arrays at run time | Tile-based compression style |
| B | Pre-built unpackers per width, chosen by a `switch` at run time | FastLanes style |
| C | Width, base and dictionary codes written into the generated source as constants | This project's proposal |

Two optimizations to switch on and off as ablations:

- **Encoded-domain predicates.** Translate the query constant into encoded form at bind time and compare packed values directly (for example `shipdate >= 1994-01-01` becomes `delta >= const - base`). Needs the base at code-generation time, so level C only.
- **Late unpacking.** Unpack filter columns first, and unpack the remaining columns only for rows that pass.

Measurements: kernel run time, code generation and compile time, GPU memory used (packed against plain), correctness against DuckDB, and the number of repeat runs needed to repay compile cost.

**Expected outcome, stated honestly.** Fitting more data is near certain. Being faster than uncompressed execution is likely. Level C clearly beating level B is uncertain: a related paper reports only 0.8% to 4.6% difference between a general kernel and query-specialized ones for filters. A negative result is still a valid finding.

## 3. Scope

| Tier | Contents |
|---|---|
| Must have | Bit-packing with frame of reference. TPC-H query 6. Levels A and C. Answers checked against DuckDB. Timing and memory results. |
| Should have | Dictionary encoding. TPC-H query 1 (grouped aggregates). Late unpacking with a selectivity sweep. Compile-time and cache measurements. |
| Stretch | Level B. Star Schema Benchmark flight 1. A second GPU model. Nsight Compute counters. |

**Out of scope:** joins, sorting on the GPU, variable-length strings, NULLs, run-length encoding, subqueries.

**Fallback if arbitrary bit widths prove too buggy by end of week 2:** byte-aligned widths (8, 16, 32 bits). This avoids values crossing word boundaries and keeps the experiment intact.

## 4. Planned design (not yet implemented)

### 4.1 Suggested layout

```
gpu-packed-query-compiler/
  packedjit/            Python package
    data.py             TPC-H generation and column export (DuckDB)
    bitpack.py          pack and unpack routines (NumPy)
    encoder.py          choose width and base, build dictionaries
    catalog.py          per-column encoding metadata, saved as JSON plus .npy
    sqlfront.py         parse (sqlglot), bind, fold constants, track decimal scale
    codegen.py          kernel source generator, levels A, B, C
    twin.py             compile the same kernel source as plain C++ and run it
    numpy_ref.py        independent NumPy reference executor
    gpu.py              CuPy runtime: compile, cache, transfer, launch
    bench.py            experiment matrix and CSV output
    cli.py              prepare / query / show-code / bench
  tests/
  scripts/greatlakes.sbatch
  README.md
```

### 4.2 Language and tools

- **Host language: Python.** The kernel is still generated CUDA C++ compiled by NVRTC, so kernel speed is unaffected.
- **SQL parsing:** sqlglot.
- **Data and reference answers:** DuckDB (`CALL dbgen(sf=...)` from its TPC-H extension).
- **GPU runtime:** CuPy `RawModule` or `RawKernel`, which compiles CUDA source strings through NVRTC.
- **Generic GPU baseline:** cuDF (needs Linux or WSL2).

### 4.3 Data representation

- Dates become days since 1970-01-01 (integers).
- Decimals become scaled integers. `DECIMAL(15,2)` is stored as cents with scale 2.
- Low-cardinality strings (`l_returnflag`, `l_linestatus`) become dictionary codes. Keep the dictionary sorted so code order matches value order.
- Every expression carries a decimal scale. Multiplication adds scales. Addition and comparison align scales first. `1 - l_discount` becomes `100 - discount` at scale 2.
- Aggregates accumulate in 64-bit integers. `AVG` is `SUM / COUNT` on the host.

### 4.4 Packed format

- Values are stored as `value - base` (frame of reference), packed least-significant-bit first into 64-bit words.
- Value `i` at width `w` starts at bit `i * w` from the chunk's word offset.
- Pad each chunk with one extra word so a two-word read is always safe.
- Branch-free unpack that avoids a shift by 64:

```cpp
unsigned long long bit = (unsigned long long)i * W;
unsigned long long word = bit >> 6, sh = bit & 63;
unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
v &= MASK;   // MASK = (1ull << W) - 1
```

- Limit widths to 32 bits or fewer in the first version. Width 0 means a constant column.
- **Two layouts:**
  - **Uniform:** one width and base for the whole column. Level C needs this, and levels A and B can read it too. Use this layout for the A/B/C comparison so all three read identical bytes.
  - **Per-chunk:** each chunk of rows has its own width, base and word offset. Compresses better. Levels A and B only. Use it for the compression-against-speed trade-off experiment.

### 4.5 Supported SQL subset

- One table.
- `WHERE` with comparisons, `BETWEEN`, `IN`, joined by `AND`, `OR`, `NOT`.
- Aggregates `SUM`, `COUNT(*)`, `MIN`, `MAX`, `AVG` over arithmetic expressions.
- `GROUP BY` on dictionary-encoded or other small-domain columns. Group id is a dense index computed from the codes.
- `ORDER BY` applied on the host to the small result.
- Constant folding needed for TPC-H: `date '1994-01-01' + interval '1' year`, `date '1998-12-01' - interval '90' day`, `0.06 - 0.01`.

### 4.6 Kernel structure

- One fused kernel per query: unpack, filter, aggregate in a single loop.
- Grid-stride loop. Each thread keeps private accumulators and adds them to the shared result once at the end with `atomicAdd` on `unsigned long long`.
- Grouped aggregates: each thread keeps a small private array (groups × aggregates) when it is small, and falls back to per-row atomics for larger group counts. Always keep a per-group count to know which groups exist.
- Use `extern "C"` on kernels so they can be found by name.
- Option to pass query constants as kernel arguments (one kernel reused across constants) or write them into the source. This supports the repeated-query experiment.

Hand-written reference kernel for TPC-H query 6 on uncompressed data, as a starting point:

```cpp
extern "C" __global__
void q6(const int* shipdate, const int* discount, const int* quantity,
        const int* price, long long n, unsigned long long* out) {
    long long local = 0;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (shipdate[i] >= 8766 && shipdate[i] < 9131 &&
            discount[i] >= 5 && discount[i] <= 7 && quantity[i] < 24)
            local += (long long)price[i] * discount[i];
    }
    atomicAdd(out, (unsigned long long)local);
}
```

8766 and 9131 are 1994-01-01 and 1995-01-01 as days since 1970. The result is at scale 4.

### 4.7 Testing without a GPU

Three backends, so most work can be done on a Mac:

1. **NumPy reference.** Unpack with NumPy and evaluate the bound query. Independent of the code generator.
2. **CPU twin.** Compile the exact generated kernel source with clang++ through a small shim that defines `__global__`, `blockIdx`, `threadIdx`, `gridDim`, `blockDim` and `atomicAdd`, then call it through `ctypes`. This tests the generated code itself.
3. **CUDA.** CuPy and NVRTC on a real GPU.

Check every result against DuckDB. Add a random-query tester within the supported subset.

### 4.8 Pitfalls already identified

- Values that straddle a 64-bit word boundary are the main source of silent wrong answers.
- TPC-H query 1's `sum_charge` multiplies three scaled integers (scale 6). It fits in 64 bits at scale factor 10 by estimate but approaches the limit at larger sizes.
- GPU calls return before the work finishes. Synchronize before stopping a timer.
- CuPy caches compiled kernels. Bypass or clear the cache when measuring compile time.
- Floating-point sums in parallel are order-dependent. Use integers throughout.

## 5. Environment facts

- **Development Mac:** Apple Silicon, about 17 GB RAM, Python 3.14 (miniconda), Apple clang 17, git, make. No cmake, no Node, no LibreOffice, no NVIDIA GPU. CUDA cannot run here.
- **GPU machines:** one teammate's laptop with an RTX 5070 Ti (believed to have 12 GB; confirm), and the University of Michigan Great Lakes cluster.
- **Great Lakes, from ARC's web pages, not verified first-hand:**
  - The instructor must request a course account. ARC funds $60.91 per student per semester.
  - Default limit of one GPU in use per student and five for the course.
  - Reserved nodes for class GPU jobs of one hour or less.
  - `gpu` partition lists V100 cards. `spgpu` lists A40 cards. Check with `sinfo`.
  - Nsight Compute counters may be blocked for non-admin users. Test on day one.
- Suggestion: create a project-local virtual environment and install numpy, duckdb, sqlglot and pytest. Install CuPy only on GPU machines.

## 6. Related work

### VLDB 2026 (PVLDB Volume 19)

| Paper | Reference | Role |
|---|---|---|
| GPU Acceleration of SQL Analytics on Compressed Data | PVLDB 19(3): 320–333 | Queries on compressed data, operator at a time, PyTorch tensor operations. No generated kernels. |
| Into the CUDA Multiverse of Runtime Compilation | PVLDB 19(12): 4658–4661 | Generates kernels per query with NVRTC on uncompressed data. Reports about 80–120 ms per NVRTC invocation. |
| Bridging the Indexing Gap in Fused GPU Query Engines | PVLDB 19(10): 2853–2865 | Interpreted "virtual query program" in one kernel. Reports 0.8% to 4.6% overhead against specialized kernels. |
| ZipFlow | PVLDB 19(12): 3888–3901 | Generates decompression kernels for data movement. Closest overlap to check. |
| Bespoke OLAP | PVLDB 19(11): 3759–3771 | LLM-synthesized engines. Background. |

VLDB 2026 workshop (ADMS): "Automated Operator Fusion for GPU-Accelerated SQL: Generation and Evolutionary Refinement".

### Not in VLDB 2026, but the closest prior work

Read these two in full before finalizing any novelty claim:

- Tile-based Lightweight Integer Compression in GPU (SIGMOD 2022)
- Accelerating GPU Data Processing using FastLanes Compression (DaMoN 2024)

Also relevant: the Crystal study (SIGMOD 2020), Data Path Fusion (arXiv 2605.10511), From Custom-Fit to Portable (arXiv 2607.07632).

### Reference repositories from the VLDB 2026 papers

The user asked that code references come only from VLDB papers.

| Repository | Paper | Useful for |
|---|---|---|
| https://github.com/MaxEmanuel/CUDACodeGeneral | CUDA Multiverse demo | NVRTC usage (`codegen/jit_compiler.hpp`), operator `produce()` code generation, TPC-H query definitions |
| https://github.com/benbii/fusebmpidx | Fused bitmap index | Fused kernel style on the Star Schema Benchmark. Includes a copy of Crystal. |
| https://github.com/zipflow-artifact/vldb2026_zipflow | ZipFlow | Bit-packing kernels (`compressors/bitpack_kernels.py`, `compressors/bitpack_comp.py`) |

**Licensing:** none of the three has a licence file at its top level (checked 2026-10-08). Study them for design and write original code. Do not copy code from them. The earlier session cloned them only to a temporary folder and had listed their files but not yet read their contents.

## 7. Novelty statement

- **Borrowed:** operator fusion, query-time code generation with NVRTC, lightweight encodings, inline decoding inside the query kernel, encoded-domain predicates, late materialization, and the evaluation method.
- **Added:** a generator that emits fused kernels over packed columns; a controlled comparison of levels A, B and C; both optimizations inside generated code; a kernel cache keyed by query shape plus encoding signature with a measured break-even; the chunk-size trade-off.
- **Do not claim:** that inline decoding or GPU code generation is new, that this beats existing packed-data systems, or that a speed-up over DuckDB proves the idea.

Prior-work checks so far were brief web searches and readings of abstracts and key sections, not full papers.

## 8. Six-week plan

| Week | Work | Checkpoint |
|---|---|---|
| 1 | Cluster accounts. Run a test kernel. Pack and unpack in Python. Hand-write query 6 on uncompressed data. | A kernel runs on a GPU and matches DuckDB |
| 2 | Encoder and catalog. Hand-write query 6 on packed data, CPU twin first. | Go or no-go: packed kernel is correct |
| 3 | Parser, binder, constant translation. Generator for level C, then level A. | Generated kernels match hand-written ones |
| 4 | Benchmark harness. First full measurements. Start dictionary encoding. | Must-have tier complete |
| 5 | Query 1, late unpacking, selectivity sweep, compile-time measurements. | Should-have tier, as far as it gets |
| 6 | Reruns, charts, report. | Submission |

Suggested split: person A on data, encoder and catalog; person B on SQL front end and code generation; person C on GPU runtime and experiments.

## 9. Status and next steps

### Done and tested on the Mac (2026-10-08)

194 tests pass (`pytest`, about 40 seconds). How to run things is in `README.md`.

- Package skeleton and virtual environment (`.venv`, Python 3.14, numpy, duckdb, sqlglot, pytest).
- `bitpack.py`: round trips for every width 0 to 32, checked against a separate big-integer packer, with targeted tests for values that cross word boundaries.
- Data export, encoder and catalog for `lineitem`. Three stored forms per column: plain, uniform, chunked.
- SQL front end and NumPy reference. TPC-H queries 6 and 1 match DuckDB.
- Code generator for levels P (plain baseline), A and C, with encoded-domain predicates, late unpacking and constants-as-arguments. Dictionary columns and grouped aggregates work.
- CPU twin. Queries 6 and 1 match DuckDB at every level and flag combination, at scale factors 0.01 and 0.1.
- Random-query tester (`packedjit fuzz`): each query runs on 10 configurations and is compared with DuckDB.
- Benchmark harness (`packedjit bench`), exercised on the twin backend only.

### Written but never run

- `packedjit/gpu.py` (CuPy runtime) and `scripts/greatlakes.sbatch`. No NVIDIA GPU was available. Both carry an UNTESTED note at the top. The Slurm account name is a placeholder.

### Not done

- Level B.
- Any measurement on a GPU. No performance result exists.
- cuDF baseline, Star Schema Benchmark, Nsight counters.
- Scale factor 1 and above. In particular query 1's `sum_charge` has not been checked for 64-bit overflow at scale factor 10.
- The two closest prior-work papers (section 6) are still unread in full.

### Where the code differs from the plan in section 4

- Level P was added: the same generated kernel over uncompressed arrays, as the baseline.
- Extra modules: `result.py`, `engine.py`, `fuzz.py`, `queries.py`.
- Padding is one word at the end of each buffer, not one per chunk. A two-word read from the last value of a chunk lands on the next chunk's first word, and the bits it picks up are masked off.
- Level A reads a uniform column through generated chunk metadata (every chunk the same base and width), so levels A and C read identical bytes. The level A source is the same for both layouts.
- Level C emits a one-word read when the width divides 64 (1, 2, 4, 8, 16, 32), since such values never cross a word boundary.
- Decimal columns whose values are all whole are stored at a lower scale. `l_quantity` is stored at scale 0 and takes 6 bits.
- Group value ranges (minimum and count per GROUP BY column) are written into the source at every level, including A. They size the output, and are column statistics rather than encoding parameters, but a level A kernel is therefore not fully independent of the data.

### Observations so far (not GPU results)

- At scale factor 0.1 the 15 exported `lineitem` columns take 34.4 MiB plain, 9.3 MiB uniform and 8.8 MiB chunked.
- With 1024-row chunks, the chunked layout is smaller than uniform only for `l_orderkey` (sorted). Every other column gets slightly larger because of the 24 bytes of metadata per chunk. The chunk-size trade-off experiment should expect this on TPC-H.
- With level C the C++ compiler can already fold `delta + base >= const` into `delta >= const - base`, so the encoded-predicate ablation may show little. Check on the GPU before spending time on it.

### Next steps

1. On a GPU machine: `pip install cupy-cuda12x` (match the CUDA version), then `packedjit fuzz --data <dir> --backend cuda`. Fix `gpu.py` until it passes.
2. Run `packedjit bench --backend cuda` at scale factors 1 and 10. Check query 1 for overflow at 10.
3. Fill in the Great Lakes account, check partition and module names, and submit `scripts/greatlakes.sbatch`.
4. Add the selectivity sweep for late unpacking and a chunk-size sweep to `bench.py`.
5. Level B, if time allows.

## 10. Other artifacts

- `~/Downloads/GPU_Compressed_Query_Compilation.pdf`: a 16-slide explainer deck (pages are images, no speaker notes).
- `~/Downloads/GPU_Compressed_Query_Compilation.pptx`: the same deck with speaker notes. It failed to open in Keynote for the user and the cause was not diagnosed. The embedded chart on slide 6 is the first suspect.
- `~/Downloads/DBMS Project Idea.pdf`: the team's original two-page proposal, which this project refines.
