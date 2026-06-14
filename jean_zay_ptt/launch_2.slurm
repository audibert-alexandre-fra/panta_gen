#!/bin/bash
#SBATCH --job-name=Trainning_PTT
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=./logs_slurm/step_1e3.out
#SBATCH --error=./logs_slurm/step_1e3.err
#SBATCH --account=spp@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/a100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py  config_instruct_multi_gpu_ft_picto_to_text_2.yaml
srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py  config_instruct_multi_gpu_ft_picto_to_text_3.yaml
srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py  config_instruct_multi_gpu_ft_picto_to_text_4.yaml