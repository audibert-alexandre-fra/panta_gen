#!/bin/bash
#SBATCH --job-name=First_Training
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=./logs_slurm/fsdp_%j.out
#SBATCH --error=./logs_slurm/fsdp_%j.err
#SBATCH --account=oou@a100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=a100

module purge
module load cpuarch/amd

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1

srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py
