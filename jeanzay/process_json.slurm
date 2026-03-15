#!/bin/bash
#SBATCH --job-name=process-json-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1                # obligatoire pour le compte v100
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH --output=./logs_slurm/job_%j.out
#SBATCH --error=./logs_slurm/job_%j.err
#SBATCH --account=bbo@v100          # compte GPU

module purge
module load cpuarch/amd

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p ./logs_slurm

# exécution Python (CPU uniquement, ne pas utiliser le GPU)
uv run python -u build_mls.py
uv run python -u process_json.py