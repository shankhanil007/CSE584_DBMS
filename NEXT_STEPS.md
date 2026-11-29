# Next steps: the second GPU run

CSE 584 project · Adithyan Raja, Shankhanil Borthakur, Jaya Singh · updated 29 November 2026 · branch `shankhanil`

## Where things stand

The first GPU run (Adithyan's RTX 5070 Ti Laptop, TPC-H scale factor 1, results in [results/gpu-sf1-20261129-165025/](results/gpu-sf1-20261129-165025/)) worked: **every answer matched DuckDB**, including 50 random queries and all 1,116 planner runs.

The timings, however, mostly measured one thing: at the end of each kernel, every thread that found a passing row added its total to the **same** memory address, and the GPU does those additions one at a time. Kernel time followed the number of passing rows (R² = 0.996–0.999 across 31 queries), not the bits read, so the planner's savings were mostly hidden.

That is now fixed in the code. Threads first add up their totals inside each warp, then inside each block, and only one thread per block touches the result (`--reduce block`, the new default). It is tested on the Mac (275 tests) but not yet timed on a GPU. Full analysis: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), section 9.8.

## 1. Rerun on the GPU (Adithyan)

**Keep the laptop plugged in.** In the first run, the first experiment ran about 2.5× slower than the rest, probably because the GPU was at low clocks.

```sh
cd CSE584_DBMS                 # the clone used for the first run
git pull                       # gets the new code on branch shankhanil
source .venv/bin/activate
pip install -e '.[dev]'
scripts/run_gpu.sh 1           # about 30 to 45 minutes
```

New in this run:

- a `reduce` experiment comparing the old per-thread additions with the per-warp and per-block versions;
- `gpu_state.csv`, which records GPU clock, temperature and power before and after every experiment;
- the GPU's L2 cache size in `cupy.txt`;
- error messages from the hand-written benchmark in `prototype_benchmark.txt`.

If the script stops, the table says where to look:

| Where it stops | Most likely cause | What to do |
|---|---|---|
| Step 1 (environment) | CuPy or the venv | `pip install -e '.[dev]' cupy-cuda12x` and retry |
| Step 3 (correctness) | The new warp/block code on a real GPU | Send the full error text to Shankhanil |
| Step 5 (prototype benchmark) | `nvcc` 12.4 too old for this GPU | Send `prototype_benchmark.txt`; see "CUDA 12.8" below |
| Finishes | Everything works | Go to step 2 |

## 2. Push the results, then run scale factor 10

```sh
git add -f results/gpu-*/
git commit -m "GPU results SF 1, block reduction"
git push

scripts/run_gpu.sh 10          # ten times more rows; about 2 hours
git add -f results/gpu-*/ && git commit -m "GPU results SF 10" && git push
```

SF 10 matters: at SF 1 the packed columns (33 MiB) may fit in the GPU's cache, which would hide the memory savings that this project is about.

## 3. What happens with the results (Shankhanil, with Claude)

- Check `gpu_state.csv` first, so that no experiment ran at low clocks.
- Answer the research question with the atomics out of the way: does the planner now save GPU time, and does time follow bits read per warp?
- Check whether filters tested one at a time are still slower than all at once on shuffled data (a negative result from the first run).
- Check with `cuobjdump -sass` that the CUDA compiler kept the one-filter-at-a-time structure.
- Build the charts and tables for the report.

## CUDA 12.8 (only for the hand-written benchmark)

`packedjit` does not need it: CuPy brings its own CUDA 12.9 compiler. Only `prototype/benchmark_gpu.cu` uses the laptop's `nvcc`, which is CUDA 12.4. The RTX 5070 Ti needs 12.8 or newer. The runbook already retries with `-arch=compute_90` (PTX that the driver compiles at start-up). If that also fails, install CUDA 12.8 inside WSL (do **not** use `apt install nvidia-cuda-toolkit`):

```sh
REPO=https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64
wget $REPO/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-8
echo 'export PATH=/usr/local/cuda-12.8/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc && nvcc --version        # should now say release 12.8
```

## Work that does not need the GPU (in parallel)

| # | Task | Why |
|---|---|---|
| 1 | Try installing **Sirius** on the GPU machine; if it will not install, switch to cuDF and note why. | Sirius is the GPU baseline named in the proposal (experiment E2). |
| 2 | Time the same queries in **DuckDB** on the CPU. | CPU baseline for experiment E2. |
| 3 | Read **GPU-FOR** (SIGMOD 2022) and **FastLanes-GPU** (DaMoN 2024) in full. | The two papers closest to ours; needed before writing novelty claims. |
| 4 | Check the deck's slide-3 figures (65.3 vs. 17.5 GiB) against the Huang et al. paper. | Quoted on our slides but never verified. |
| 5 | Find out the **final report deadline**. | Decides how much stretch work fits. |

## One decision

All new work is on the `shankhanil` branch; `main` is unchanged. When the team is happy with it, merge it into `main` (or open a pull request and review it first).

## What is tested where

| Possible problem | Covered |
|---|---|
| Wrong answer from the generated code | Mac (CPU copy of every kernel) and GPU (first run) |
| Kernel reads more data than the planner says | Mac and GPU: kernel counters equal the planner's exact count |
| The new warp/block code gives a wrong total | Mac: run with one real thread per GPU thread and real barriers; GPU: step 3 of the rerun |
| CUDA code does not compile | Mac (clang type-check) and GPU (NVRTC compiled every kernel in the first run) |
| Speed | GPU only; the first run's timings are dominated by the old atomics |
| The CUDA compiler reordering reads | GPU only (`cuobjdump`) |
