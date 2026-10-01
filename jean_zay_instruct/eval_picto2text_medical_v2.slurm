#!/bin/bash
#SBATCH --job-name=eval_picto2text_medical_v2
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=./logs_slurm/eval_picto2text_medical_v2_%a.out
#SBATCH --error=./logs_slurm/eval_picto2text_medical_v2_%a.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/h100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Compute nodes have no internet: Ministral-3-8B-Instruct-2512 is loaded from
# src/panta_gen/pre_trained_weights/mistralai/Ministral-3-8B-Instruct-2512/, to download once on a login node:
#   uv run --no-sync python ../src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --download_only
export HF_HUB_OFFLINE=1

# Picto -> text few-shot (0 to 10 shots) on corpus_medical_v2.json, 5 seeds (= 5 choices / orders of the few-shot
# examples), one model per array task. The Panta checkpoints must be in src/panta_gen/training/checkpoints/.
# Results: src/panta_gen/evaluation/picto2text_system1/results/<model>/seed<s>/<config>.json
# Report:  src/panta_gen/evaluation/picto2text_system1/rapport.txt (rewritten by each task with the results available;
#          after the 3 tasks: uv run --no-sync python ../src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --report_only)
# Already computed configs are skipped: relaunch the same script after a timeout.
MODELS=(mistral instruct_full_model_fsdp_lr1e6_lrdec1e5 picto_to_text_ft_instruct_7e6)

srun uv run --no-sync python -u ../src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py \
    --models ${MODELS[$SLURM_ARRAY_TASK_ID]} --seeds 0 1 2 3 4
