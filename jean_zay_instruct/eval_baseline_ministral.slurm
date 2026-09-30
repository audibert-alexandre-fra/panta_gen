#!/bin/bash
#SBATCH --job-name=eval_baseline_ministral
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=./logs_slurm/eval_baseline_ministral.out
#SBATCH --error=./logs_slurm/eval_baseline_ministral.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/h100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Compute nodes have no internet: Ministral-3-8B-Instruct-2512 must already be in the HF cache
export HF_HUB_OFFLINE=1

# Whole french_instruct test set (1285 samples) -> src/panta_gen/evaluation/eval_instruct_test/baseline_ministral_3_8b_instruct/results.jsonl
# Add --panta_checkpoint <name> to add the answers of a Panta checkpoint (its eval_instruct_test results.jsonl must exist)
srun uv run --no-sync python -u ../src/panta_gen/evaluation/eval_instruct_baseline_ministral.py
