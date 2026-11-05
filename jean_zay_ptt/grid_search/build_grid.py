"""Build the configs and the .slurm of the picto2text (adapter_decoder) grid search.

Grid: learning rate of the vision adapter x beta2 x weight decay.
- configs: src/panta_gen/config/grid_picto_to_text/ (the training script reads the configs from src/panta_gen/config/)
- slurm: jean_zay_ptt/grid_search/slurm/ (to submit from jean_zay_ptt/, see launch_grid.sh)

Usage (from anywhere): python3 build_grid.py
"""
import itertools
from pathlib import Path

import yaml

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
BASE_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / "config_instruct_multi_gpu_picto_to_text_adapter_decoder.yaml"
CONFIG_SUBFOLDER = "grid_picto_to_text"
FOLDER_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / CONFIG_SUBFOLDER
FOLDER_SLURM = CURRENT_PATH / "slurm"

LEARNING_RATES = {"1e-4": 1e-4, "5e-5": 5e-5, "2e-5": 2e-5, "1e-5": 1e-5}
BETAS2 = {"0.999": 0.999, "0.98": 0.98}  # 0.999: default value of AdamW
WEIGHT_DECAYS = {"0.1": 0.1, "0.01": 0.01}

NB_STEPS = 20000
STEPS_EVALUATE_SAVE = 4000
NB_WARMUP_STEPS = NB_STEPS // 10  # 10% of warmup
NB_SAMPLES_VAL = 256  # also the size of the train subset evaluated
EXPERIMENT_NAME = "picto_to_text_instruct_fp32_adapter_decoder_grid_search"

SLURM_TEMPLATE = """#!/bin/bash
# Grid search picto2text (adapter_decoder): lr={lr_name} beta2={beta2_name} weight_decay={wd_name}
#SBATCH --job-name=PTT_{name}
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=./logs_slurm/grid_search/{name}.out
#SBATCH --error=./logs_slurm/grid_search/{name}.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

# Hyperparameters tested
LEARNING_RATE={lr_name}
BETA2={beta2_name}
WEIGHT_DECAY={wd_name}

module purge
module load arch/a100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p ./logs_slurm/grid_search ../src/panta_gen/training/checkpoints

echo "Grid search picto2text: lr=$LEARNING_RATE beta2=$BETA2 weight_decay=$WEIGHT_DECAY"
srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py {config_name}
"""


def main() -> None:
    base_config = BASE_CONFIG.read_text(encoding="utf-8")
    FOLDER_CONFIG.mkdir(parents=True, exist_ok=True)
    FOLDER_SLURM.mkdir(parents=True, exist_ok=True)
    for (lr_name, lr), (beta2_name, beta2), (wd_name, wd) in itertools.product(
        LEARNING_RATES.items(), BETAS2.items(), WEIGHT_DECAYS.items()
    ):
        name = f"lr_{lr_name}_beta2_{beta2_name}_wd_{wd_name}"
        config = yaml.safe_load(base_config)
        training = config["training"]
        training["experiment_name"] = EXPERIMENT_NAME
        # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
        training["run_name"] = f"picto_to_text_instruct_fp32_adapter_decoder_lr_{lr_name}_beta2_{beta2_name}"
        training["learning_rate"] = lr
        training["learning_rate_adapter"] = lr
        training["learning_rate_decoder"] = lr
        training["beta2"] = beta2
        training["weight_decay"] = wd
        training["nb_steps"] = NB_STEPS
        training["nb_warmup_steps"] = NB_WARMUP_STEPS
        training["steps_evaluate_model"] = STEPS_EVALUATE_SAVE
        training["steps_save_model"] = STEPS_EVALUATE_SAVE
        config["datasets"]["nb_samples_val"] = NB_SAMPLES_VAL
        path_config = FOLDER_CONFIG / f"config_picto_to_text_adapter_decoder_{name}.yaml"
        path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path_slurm = FOLDER_SLURM / f"launch_{name}.slurm"
        path_slurm.write_text(
            SLURM_TEMPLATE.format(
                name=name,
                lr_name=lr_name,
                beta2_name=beta2_name,
                wd_name=wd_name,
                config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
            ),
            encoding="utf-8",
        )
        print(f"{path_config}\n{path_slurm}")


if __name__ == "__main__":
    main()
