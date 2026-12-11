#!/bin/bash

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

source .venv/bin/activate

scripts/run_gpu.sh "${SF:-1}"
