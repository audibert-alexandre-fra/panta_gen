#!/bin/bash
#SBATCH --job-name=Judge_Qwen3
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=./logs_slurm/judge_%j.out
#SBATCH --error=./logs_slurm/judge_%j.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

# Sample: sbatch --time=01:00:00 launch.slurm --sample 300
# All the answers: sbatch launch.slurm

module purge
module load arch/a100

set -x -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

srun .venv/bin/python -u judge.py --gpus "$SLURM_GPUS_ON_NODE" "$@"
