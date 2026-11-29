#!/bin/bash
# UNTESTED: written without access to Great Lakes. The account, partition and
# module names below are guesses from ARC's web pages. Check each one
# (`my_accounts`, `sinfo -p gpu,spgpu`, `module spider cuda`) before the first
# submission.
#
# Submit from the repository root:  sbatch scripts/greatlakes.sbatch
# Override the scale factor:        sbatch --export=ALL,SF=10 scripts/greatlakes.sbatch
#
# The job runs scripts/run_gpu.sh, which checks correctness on the GPU first
# and stops at the first answer that differs from DuckDB.

#SBATCH --job-name=packedjit
#SBATCH --account=CHANGE_ME_class_account
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail
mkdir -p results

module purge
module load python cuda

# One-time setup, on a login node:
#   python -m venv .venv && source .venv/bin/activate
#   pip install -e '.[dev]' cupy-cuda12x      # match the loaded CUDA version
source .venv/bin/activate

scripts/run_gpu.sh "${SF:-1}"
