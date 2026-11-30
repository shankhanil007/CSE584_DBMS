# Next steps

CSE 584 project · Adithyan Raja, Shankhanil Borthakur, Jaya Singh · updated 30 November 2026 · branch `sirius`

**Do this first:** section 1, rerun the Sirius comparison on the GPU laptop. The first attempt (30 November, `results/sirius-sf10-20261130-130602/`) got no Sirius results: its 727 MB GPU backend failed to install. The rerun also measures the planner with its overhead fixed, and a fairer DuckDB baseline. Sections 2 to 4 (the report, optional extra runs, smaller items) follow.

## 1. Rerun the Sirius comparison (GPU machine, about 1.5 hours plus the Sirius download)

### What it is

Sirius (CIDR 2026) is the GPU SQL system named in our proposal as the E2 baseline. It is a DuckDB extension that runs ordinary DuckDB SQL on the GPU. One script, `scripts/run_sirius.sh`, times the same 32 queries (TPC-H Q1, Q6 and the 30 Q6 variants) at SF 10, in three row orders (TPC-H, sorted by ship date, shuffled), in:

- **Sirius**, with `lineitem` pinned on the GPU, its own compression on (`sirius`) and off (`sirius-raw`), and CPU fallback off, so a query it cannot run on the GPU fails visibly;
- **Sirius with GPU execution switched off** (`sirius-cpu`);
- **DuckDB** on the CPU (all threads), on a checkpointed, compressed file (`duckdb-file`, the fair baseline) and on an uncompressed in-memory copy (`duckdb`);
- **our engine**: kernel time (plain, packed, planner) and end to end (SQL in, rows out).

Every answer is checked against DuckDB. The script ends by printing `packedjit report`. It only reads code and writes a new folder under `results/`; it changes nothing else.

### Instructions for an AI assistant running this

- Run the commands below in order, from the repository root, in the project's virtual environment.
- Before starting, check `git log --oneline -1` shows a commit newer than `949b9e3`, and that `scripts/run_sirius.sh` mentions `SKIP_SIRIUS`. If not, `git pull --ff-only`.
- Work only on branch `sirius`; do not switch to, commit to or push any other branch.
- **Do not edit any code or script.** If a step fails, use the table under "If something goes wrong". If the failure is not in the table, stop and report the full error text.
- Commit **only** the new `results/sirius-*` folder, on branch `sirius`. Never commit to or push `main`, and never `git push --force`.
- When done, report: the last 40 lines of the script's output, and the contents of `sirius_load.txt`, whether `report.md` shows numbers in the `sirius` columns or "failed", and section 10 of `report.md` (planning overhead).

### What the machine needs

- Linux or WSL2 Ubuntu with an NVIDIA GPU of compute capability 7.5 or newer, and a CUDA 12 driver ≥ 570.26 (Sirius's README). The project's GPU runs used an RTX 5070 Ti Laptop (12 GB, driver 615.78) under WSL.
- Python 3.10 or newer, git, a C++ compiler (`g++`, for the test suite), and internet access. Sirius's GPU backend for CUDA 13 is a 727 MB download (once); at 900 s the connection needs about 1 MB/s.
- Disk: about 30 GB at SF 10 (three prepared row orders of about 8 GB each, plus temporary `lineitem` copies of a few GB while DuckDB and Sirius run). RAM: DuckDB's in-memory copy of `lineitem` at SF 10 took about 9 GB in the earlier runs.

### Commands

In the clone used for the first attempt (its `data/` folders save about 30 minutes):

```sh
cd cse584-sirius
git checkout sirius && git pull --ff-only
source .venv/bin/activate
pip install -e '.[dev]'
python -m packedjit.baselines /tmp/sirius_check   # installs Sirius, prints its status; must end with "Sirius GPU backend loaded"
scripts/run_sirius.sh 10

git add -f results/sirius-*/
git commit -m "Sirius comparison, SF 10, second attempt"
git push origin sirius
```

Or from a fresh clone of the `sirius` branch:

```sh
git clone -b sirius https://github.com/shankhanil007/CSE584_DBMS.git cse584-sirius
cd cse584-sirius
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e '.[dev]' cupy-cuda12x     # DuckDB 2.0.1 (Sirius needs it), CuPy for our kernels
python -c "import duckdb, cupy; print('DuckDB', duckdb.__version__); print(cupy.cuda.runtime.getDeviceProperties(0)['name'])"
cat /proc/sys/kernel/io_uring_disabled  # 0 = io_uring enabled (Sirius needs it); see the table if 1 or 2

pytest -q                                # optional, about 3 minutes: 329 tests on the CPU (some skip without clang)
scripts/run_sirius.sh 10                 # first run also prepares data/sf10_{tpch,sorted,shuffled} (about 30 min)

git add -f results/sirius-*/
git commit -m "Sirius comparison, SF 10"
git push origin sirius
```

Total time: about 1.5 hours at SF 10 with prepared data, plus the data preparation on a fresh clone. Keep a laptop plugged in.

### What a successful run produces

The folder `results/sirius-sf10-<timestamp>/` contains:

| File | What it holds |
|---|---|
| `sirius_load.txt` | DuckDB's version, `sirius_status()` (`backend_loaded: True`) and "Sirius GPU backend loaded" |
| `planner_<order>.csv`, `endtoend_<order>.csv`, `duckdb_<order>.csv`, `sirius_<order>.csv` | One file per system and row order (`tpch`, `sorted`, `shuffled`) |
| `report.md` | Every system side by side, per row order |
| `gpu_trace.csv` | GPU clocks and memory every 0.5 s |
| `nvidia-smi.txt`, `uname.txt`, `disk.txt`, `commit.txt` | The environment |

In `sirius_<order>.csv`, `correct = 1` means Sirius ran the query on the GPU and matched DuckDB. A record with an empty time and "failed on GPU: ..." in `detail` means Sirius could not run it on the GPU. That is a result, not an error in our script.

### If something goes wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| `pip install` fails on `duckdb>=2.0.1` | Old pip | `pip install -U pip`, then repeat |
| The `cupy` check fails | No GPU visible, or a CuPy wheel that does not match the CUDA driver | Check `nvidia-smi`; try `pip install cupy-cuda13x` for a CUDA 13 driver |
| Step 1 stops with "Sirius cannot use the GPU", and `sirius_load.txt` shows an install failure or timeout | Slow download of the 727 MB backend | Rerun with a longer limit: `PACKEDJIT_SIRIUS_HTTP_TIMEOUT=3600 scripts/run_sirius.sh 10`. If it fails again, send `sirius_load.txt`. |
| Step 1 stops with any other `fallback_reason` | Unsupported platform, WSL or driver | Run everything else with `SKIP_SIRIUS=1 scripts/run_sirius.sh 10` (it still measures the planner fix and DuckDB), commit both results folders, and send `sirius_load.txt` and `uname.txt`. The report then says Sirius could not run, and cuDF stays the GPU baseline. |
| `io_uring_disabled` prints 1 or 2, and Sirius errors mention io_uring | io_uring switched off | `sudo sysctl -w kernel.io_uring_disabled=0`, then rerun the script (as Sirius's README recommends) |
| The script stops at step 2 with "cannot read .../source.duckdb" | The data was written by DuckDB 1.5 | Run the `mv` command it prints, then rerun the script |
| "Sirius failed on <order>", or many records "failed on GPU" | Sirius crashed, or does not support something | Nothing to do; the script continues. Send the `sirius_<order>.txt` files. |
| "pin_table failed" in `sirius-raw` records | Out of GPU memory without compression | Rerun with lower caps: `PACKEDJIT_SIRIUS_GPU_FRACTION=0.6 PACKEDJIT_SIRIUS_HOST_BYTES=2Gi scripts/run_sirius.sh 10` |
| Out of host memory (WSL killed the process) | DuckDB's in-memory copy plus Sirius's pinned memory | Use `PACKEDJIT_SIRIUS_HOST_BYTES=2Gi` and close other programs |
| Any other error | | Stop and send the full error text |

### What happens next (Shankhanil, with Claude)

`packedjit report results/sirius-sf10-<timestamp>` compares Sirius with our planner (kernel and end to end) and DuckDB per row order, including GPU memory: Sirius's pinned columns against our packed columns. Section 10 says whether planning now pays for itself. Then PROJECT_CONTEXT.md section 9.13 gets the results.

## Where things stand (context)

**Read with the fourth run in mind** (30 November; PROJECT_CONTEXT.md section 9.13): the planner's own CPU time was up to 363 ms per query, more than it saved on all 32 queries. That is fixed in code (0.04–0.5 ms, identical plans), not yet measured on the GPU machine. The figures below are kernel times.

Three earlier GPU runs on the RTX 5070 Ti Laptop (SF 1 and SF 10) matched DuckDB everywhere. The third run, [results/gpu-sf10-20261129-212553/](results/gpu-sf10-20261129-212553/), tested the changes made after the second:

- **The planner now helps or breaks even on every row order.** Against the unplanned packed kernel: −4% on TPC-H order, −38% on sorted rows, +0.6% on shuffled rows (it was +11%, −4% and +18%). It picks a configuration within 2–7% of the best one tried.
- **Zone skipping now works.** Testing each chunk once instead of every row made it 23% faster on sorted data.
- **Q1 got 3–6× faster** once its group totals stayed in registers, and now benefits from packing (packed 2.8 ms vs. plain 4.2 ms).
- **E2:** our planner's kernels are about 12× faster than DuckDB (24 CPU threads, compressed file) and 23× faster than its uncompressed in-memory table, across 32 queries (our kernel time against its whole query). End to end, before the planning fix, we were slower than the file on 16–22 of 32 queries. cuDF, untuned, was slower than DuckDB. Packed data needs 2.8× less GPU memory.
- **One prediction failed.** 32-bit arithmetic saved only 1–5% at SF 10, because packed kernels are close to memory-bound there. It saved 8–13% at SF 1, where the data fits in the GPU's cache.

Full analysis: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), sections 9.11 to 9.13. Every table: `packedjit report results/gpu-sf10-20261129-212553`.

## 2. The report (whole team)

Use PROJECT_CONTEXT.md sections 3 and 5 (question, rules, experiments) and 9.9–9.13 (results). Take every table from `packedjit report`, and build the charts from the same CSV files. Label every number measured or derived.

Main figures:

1. The planner before and after, by row order (9.11).
2. Zone skipping per row against per chunk, on sorted data.
3. Kernel time against bits read per warp and per thread: the warp model explains about 70%, the thread model 10–30%.
4. Regret of the planner against the best configuration.
5. Q1 with group totals in local memory against in registers.
6. E2: ours against Sirius, DuckDB (both storages) and cuDF, with GPU memory; end to end and kernel times in separate columns.
7. **Planner overhead** (PROJECT_CONTEXT.md section 9.13): CPU planning time against GPU time saved, by number of filters, before and after the fix.

Report the honest parts too:
- **the planner's overhead:** planning took up to 363 ms and saved at most 0.63 ms, so it paid off on 0 of 32 queries; kernel-only timing hid this for three runs. Then what fixed it (one cost per subset of filters, constant columns, sampled chunks), that the plans did not change, and the rerun's figures;
- the first DuckDB baseline being uncompressed (23×, against 12× for a compressed table);
- the 32-bit prediction that failed, and why;
- the planner's one misjudgment on TPC-H order;
- compile time on a cold query (about 55 ms, longer than DuckDB's 16 ms for Q6) and how the kernel cache removes it;
- cuDF being untuned;
- Sirius as a general SQL engine against our one-kernel-per-query compiler (compare end-to-end times, not only kernel times).

## 3. Optional: a fourth GPU run

Only if there is time before the deadline, and with the code changes listed in PROJECT_CONTEXT.md section 13, step 3:

- a sweep from sorted to shuffled (shuffled within windows of k rows), showing where splitting filters starts to pay;
- SASS capture (the inspection script is now fixed);
- Nsight Compute: needs *Allow access to the GPU performance counters to all users* in the Windows NVIDIA Control Panel. The third run was refused (`ERR_NVGPUCTRPERM`).

## 4. Smaller items

| # | Task | Why |
|---|---|---|
| 1 | The hand-written benchmark needs a CUDA toolkit newer than 12.8 (glibc header conflict), or drop it. | M1 is already met by the generated plain and packed kernels. |
| 2 | Read **GPU-FOR** and **FastLanes-GPU** in full. | Needed before novelty claims. |
| 3 | Check the slide-3 figures against Huang et al. | Quoted but never verified. |
| 4 | Find out the **final report deadline**. | Decides whether section 3 fits. |

## Branches

All work is on `shankhanil`; the Sirius comparison is on `sirius`, branched from it. `origin/main` has 7 commits from someone else that are on neither branch; look at them before merging. Merge when the team is happy (or open a pull request and review it first).
