# Next steps: writing it up

CSE 584 project · Adithyan Raja, Shankhanil Borthakur, Jaya Singh · updated 29 November 2026 · branch `shankhanil`

## Where things stand

Three GPU runs on the RTX 5070 Ti Laptop (SF 1 and SF 10) matched DuckDB everywhere. The third run, [results/gpu-sf10-20261129-212553/](results/gpu-sf10-20261129-212553/), tested the changes made after the second:

- **The planner now helps or breaks even on every row order.** Against the unplanned packed kernel: −4% on TPC-H order, −38% on sorted rows, +0.6% on shuffled rows (it was +11%, −4% and +18%). It picks a configuration within 2–7% of the best one tried.
- **Zone skipping now works.** Testing each chunk once instead of every row made it 23% faster on sorted data.
- **Q1 got 3–6× faster** once its group totals stayed in registers, and now benefits from packing (packed 2.8 ms vs. plain 4.2 ms).
- **E2:** our packed kernels are about 22× faster than DuckDB (24 CPU threads) across 31 queries. cuDF, untuned, was slower than DuckDB. Packed data needs 2.8× less GPU memory.
- **One prediction failed.** 32-bit arithmetic saved only 1–5% at SF 10, because packed kernels are close to memory-bound there. It saved 8–13% at SF 1, where the data fits in the GPU's cache.

Full analysis: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), section 9.11. Every table: `packedjit report results/gpu-sf10-20261129-212553`.

## 1. The report (whole team)

Use PROJECT_CONTEXT.md sections 3 and 5 (question, rules, experiments) and 9.9–9.11 (results). Take every table from `packedjit report`, and build the charts from the same CSV files. Label every number measured or derived.

Main figures:

1. The planner before and after, by row order (9.11).
2. Zone skipping per row against per chunk, on sorted data.
3. Kernel time against bits read per warp and per thread: the warp model explains about 70%, the thread model 10–30%.
4. Regret of the planner against the best configuration.
5. Q1 with group totals in local memory against in registers.
6. E2: ours against DuckDB and cuDF, with GPU memory.

Report the honest parts too:
- the 32-bit prediction that failed, and why;
- the planner's one misjudgment on TPC-H order;
- compile time on a cold query (about 55 ms, longer than DuckDB's 16 ms for Q6) and how the kernel cache removes it;
- cuDF being untuned;
- Sirius not tried.

## 2. Optional: a fourth GPU run

Only if there is time before the deadline, and with the code changes listed in PROJECT_CONTEXT.md section 13, step 3:

- a sweep from sorted to shuffled (shuffled within windows of k rows), showing where splitting filters starts to pay;
- SASS capture (the inspection script is now fixed);
- Nsight Compute: needs *Allow access to the GPU performance counters to all users* in the Windows NVIDIA Control Panel. The third run was refused (`ERR_NVGPUCTRPERM`).

## 3. Smaller items

| # | Task | Why |
|---|---|---|
| 1 | Try **Sirius** once on the laptop; note the outcome. | The GPU baseline named in the proposal. |
| 2 | The hand-written benchmark needs a CUDA toolkit newer than 12.8 (glibc header conflict), or drop it. | M1 is already met by the generated plain and packed kernels. |
| 3 | Read **GPU-FOR** and **FastLanes-GPU** in full. | Needed before novelty claims. |
| 4 | Check the slide-3 figures against Huang et al. | Quoted but never verified. |
| 5 | Find out the **final report deadline**. | Decides whether step 2 fits. |

## One decision

All work is on the `shankhanil` branch; `main` is unchanged. Merge when the team is happy with it (or open a pull request and review it first).
