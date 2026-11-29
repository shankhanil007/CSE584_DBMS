#!/bin/bash
# UNTESTED: written without access to Great Lakes. The account, partition and
# module names below are guesses from ARC's web pages. Check each one
# (`my_accounts`, `sinfo -p gpu,spgpu`, `module spider cuda`) before the first
# submission.
#
# Submit from the repository root:  sbatch scripts/greatlakes.sbatch
# Override the scale factor:        sbatch --export=ALL,SF=10 scripts/greatlakes.sbatch

#SBATCH --job-name=packedjit
#SBATCH --account=CHANGE_ME_class_account
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail

SF="${SF:-1}"
DATA="data/sf${SF}"
mkdir -p results

module purge
module load python cuda

# One-time setup, on a login node:
#   python -m venv .venv && source .venv/bin/activate
#   pip install -e '.[dev]' cupy-cuda12x      # match the loaded CUDA version
source .venv/bin/activate

nvidia-smi
[ -f "${DATA}/catalog.json" ] || packedjit prepare --sf "${SF}" --out "${DATA}"

# Correctness first: the GPU path has never been run. Stop if anything differs
# from DuckDB.
packedjit fuzz --data "${DATA}" --backend cuda --count 50 --seed 1

packedjit bench --data "${DATA}" --backend cuda --repeats 20 \
    --out "results/bench-sf${SF}-${SLURM_JOB_ID}.csv"
