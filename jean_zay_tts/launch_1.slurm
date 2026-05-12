#!/bin/bash
#SBATCH --job-name=First_Training_TTS-1E-5
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=15:00:00
#SBATCH --output=./logs_slurm/sst_%j.out
#SBATCH --error=./logs_slurm/sst1_E_5_%j.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/a100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py  config_instruct_multi_gpu_text_to_speech_2.yaml