"""Build the configs and the .slurm of the text2picto (adapter_decoder) runs extended to 40k steps.

Best hyperparameters of the grid search (see analyse/text2picto/): beta2=0.999, weight_decay=0.01, and the two
learning rates tied at 24k steps (2e-5 and 5e-5), trained from scratch for 40k steps.
- configs: src/panta_gen/config/extend_text_to_picto/ (the training script reads the configs from src/panta_gen/config/)
- slurm: jean_zay_ttp/extend_40k/slurm/ (to submit from jean_zay_ttp/, see launch_runs.sh)

Usage (from anywhere): python3 build_runs.py
"""
from pathlib import Path

import yaml

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
BASE_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / "config_instruct_multi_gpu_text_to_picto_adapter_decoder.yaml"
CONFIG_SUBFOLDER = "extend_text_to_picto"
FOLDER_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / CONFIG_SUBFOLDER
FOLDER_SLURM = CURRENT_PATH / "slurm"

LEARNING_RATES = {"5e-5": 5e-5, "2e-5": 2e-5}
BETA2 = 0.999
WEIGHT_DECAY = 0.01

NB_STEPS = 40000
STEPS_EVALUATE_SAVE = 4000
NB_SAMPLES_VAL = 512  # 128 in the grid search: also the size of the train subset evaluated
NB_WARMUP_STEPS = NB_STEPS // 10  # 10% of warmup, as in the grid search
EXPERIMENT_NAME = "text_to_picto_instruct_fp32_adapter_decoder_40k"

SLURM_TEMPLATE = """#!/bin/bash
# text2picto (adapter_decoder) 40k steps: lr={lr_name} beta2={beta2} weight_decay={wd}
#SBATCH --job-name=TTP_40k_{name}
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=./logs_slurm/extend_40k/{name}.out
#SBATCH --error=./logs_slurm/extend_40k/{name}.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/a100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p ./logs_slurm/extend_40k ../src/panta_gen/training/checkpoints

echo "text2picto 40k steps: lr={lr_name} beta2={beta2} weight_decay={wd}"
srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py {config_name}
"""


def main() -> None:
    base_config = BASE_CONFIG.read_text(encoding="utf-8")
    FOLDER_CONFIG.mkdir(parents=True, exist_ok=True)
    FOLDER_SLURM.mkdir(parents=True, exist_ok=True)
    for lr_name, lr in LEARNING_RATES.items():
        name = f"lr_{lr_name}_beta2_{BETA2}_wd_{WEIGHT_DECAY}"
        config = yaml.safe_load(base_config)
        training = config["training"]
        training["experiment_name"] = EXPERIMENT_NAME
        # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
        training["run_name"] = f"text_to_picto_instruct_fp32_adapter_decoder_40k_lr_{lr_name}_beta2_{BETA2}"
        training["learning_rate"] = lr
        training["learning_rate_adapter"] = lr
        training["learning_rate_decoder"] = lr
        training["beta2"] = BETA2
        training["weight_decay"] = WEIGHT_DECAY
        training["nb_steps"] = NB_STEPS
        training["nb_warmup_steps"] = NB_WARMUP_STEPS
        training["steps_evaluate_model"] = STEPS_EVALUATE_SAVE
        training["steps_save_model"] = STEPS_EVALUATE_SAVE
        config["datasets"]["nb_samples_val"] = NB_SAMPLES_VAL
        path_config = FOLDER_CONFIG / f"config_text_to_picto_adapter_decoder_40k_{name}.yaml"
        path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path_slurm = FOLDER_SLURM / f"launch_40k_{name}.slurm"
        path_slurm.write_text(
            SLURM_TEMPLATE.format(
                name=name, lr_name=lr_name, beta2=BETA2, wd=WEIGHT_DECAY,
                config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
            ),
            encoding="utf-8",
        )
        print(f"{path_config}\n{path_slurm}")


if __name__ == "__main__":
    main()
