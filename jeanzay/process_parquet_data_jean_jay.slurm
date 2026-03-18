#!/bin/bash
#SBATCH --job-name=Test-1GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=15:00:00
#SBATCH --output=./logs_slurm/job_%j.out
#SBATCH --error=./logs_slurm/job_%j.err
#SBATCH --account=oou@a100
#SBATCH --constraint=a100

module purge
module load cpuarch/amd

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1

uv run python build_dataset.py