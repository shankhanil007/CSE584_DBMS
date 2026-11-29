# Next steps: running packedjit on a GPU

CSE 584 project · Adithyan Raja, Shankhanil Borthakur, Jaya Singh · 29 November 2026 · branch `shankhanil`

## Where things stand

The query compiler, the encoding-aware planner (all five rules) and the experiment harness are finished and pass 260 tests on a Mac. Every answer matches DuckDB at TPC-H scale factors 0.01 and 1. **Nothing has run on an NVIDIA GPU yet**, so there are no timings. Everything below is about getting the code onto a GPU, plus work that can happen in parallel.

Full background: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). Branch: <https://github.com/shankhanil007/CSE584_DBMS/tree/shankhanil>

## 1. Pick a GPU machine (today)

- **Option A: Adithyan's laptop** (RTX 5070 Ti, WSL Ubuntu). Fastest route if he is available.
- **Option B: the Great Lakes cluster.** Needs the course account; check whether the instructor has requested it. The job file is `scripts/greatlakes.sbatch` (fill in the account name first).

## 2. Set up that machine

In the Linux terminal (WSL Ubuntu on the laptop), check the GPU and the CUDA compiler:

```sh
nvidia-smi                 # must show the GPU
nvcc --version             # must say CUDA 12.8 or newer
```

**Adithyan's laptop currently has CUDA 12.4** (seen on 29 November). The RTX 5070 Ti is a Blackwell GPU, and CUDA added Blackwell support in 12.8. With 12.4, `nvcc -arch=native` cannot build code for it, and CuPy's built-in compiler (NVRTC) may refuse it too. Also check the top of `nvidia-smi`: the line "CUDA Version" must say 12.8 or higher (that is the driver's limit), and it must name the RTX 5070 Ti.

**Recommended: install CUDA 12.8 inside WSL** (NVIDIA's WSL-Ubuntu package; do **not** use `apt install nvidia-cuda-toolkit`, which is older still):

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

**Fallback if installing is not possible:** keep 12.4 and try anyway. For the hand-written benchmark, `nvcc -arch=compute_90` builds PTX that the driver compiles for the GPU at start-up (the runbook does this automatically if `-arch=native` fails). For packedjit, step 3 of the runbook shows whether CuPy copes; an error mentioning "gpu-architecture" or "sm_120" means CUDA 12.8 is needed after all.

Work in a fresh clone of the repository, not the old `~/cse584_project` folder from the midterm:

```sh
git clone -b shankhanil https://github.com/shankhanil007/CSE584_DBMS.git
cd CSE584_DBMS
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]' cupy-cuda12x
pytest -q                  # should end with "260 passed"
```

## 3. Run the runbook

```sh
scripts/run_gpu.sh 1
```

This takes roughly 15 to 30 minutes. It runs the CPU tests, prepares TPC-H in three row orders, checks Q6, Q1 and 50 random queries on the GPU against DuckDB, then runs the experiments and the midterm benchmark. It stops at the first answer that differs from DuckDB. Where it stops tells you what is wrong:

| Where it stops | Most likely cause | What to do |
|---|---|---|
| Step 1 (environment) | CuPy or CUDA not installed correctly | Fix the install; check `nvidia-smi` and the CuPy version |
| Step 3 (correctness) | `gpu.py` meets real CuPy for the first time (or CUDA 12.4 is too old) | Send the full error text to Shankhanil |
| Step 5 (prototype) | `nvcc` flags | The runbook already retries with `-arch=compute_90`; if that fails too, install CUDA 12.8 (step 2) |
| Finishes | Everything works | Go to step 4 |

## 4. Save the results

```sh
git add -f results/gpu-*/
git commit -m "GPU results SF 1"
git push
```

Then run `scripts/run_gpu.sh 10` (scale factor 10, about ten times larger) and push again. The `results/` folder is ignored by git on purpose, hence `-f`.

## 5. Bring the results back

Once they are pushed, the next round of work (with Claude) is:

- add the measured GPU times to `PROJECT_CONTEXT.md`;
- answer the research question with real numbers: does the planner save GPU time, and when do warps erase the saving?
- check with `cuobjdump -sass` that the CUDA compiler kept the one-filter-at-a-time structure;
- build the charts and tables for the report.

## Work that does not need the GPU (in parallel)

| # | Task | Why |
|---|---|---|
| 1 | Try installing **Sirius** on the GPU machine early; if it will not install, switch to cuDF and note why. | Sirius is the GPU baseline named in the proposal (experiment E2). |
| 2 | Time the same queries in **DuckDB** on the CPU. | CPU baseline for experiment E2. |
| 3 | Read **GPU-FOR** (SIGMOD 2022) and **FastLanes-GPU** (DaMoN 2024) in full. | The two papers closest to ours; needed before writing novelty claims. |
| 4 | Check the deck's slide-3 figures (65.3 vs. 17.5 GiB) against the Huang et al. paper. | Quoted on our slides but never verified. |
| 5 | Find out the **final report deadline**. | Decides how much stretch work fits. |

## One decision

All new work is on the `shankhanil` branch; `main` is unchanged. When the team is happy with it, merge it into `main` (or open a pull request and review it first).

## What is already tested on a Mac, and what is not

| Possible problem on the GPU | Covered without a GPU? |
|---|---|
| Wrong answer from the generated code | Yes: kernels run on the CPU and are compared with DuckDB |
| Kernel reads more data than the planner says | Yes: kernel counters equal an independent count |
| `gpu.py` passes arguments or reads results wrongly | Yes: tested against a stand-in for CuPy |
| CUDA code does not compile | Mostly: clang type-checks it as CUDA |
| CuPy or NVRTC not working on that GPU | No: needs the GPU |
| Problems only when threads truly run at once | No: needs the GPU |
| Speed of anything | No: needs the GPU |
| The CUDA compiler reordering reads | No: needs the GPU (`cuobjdump`) |

Timings printed on a Mac come from a CPU loop and mean nothing for the GPU. Unpack counts are exact on any machine and count as results (see [docs/results/](docs/results/)).
