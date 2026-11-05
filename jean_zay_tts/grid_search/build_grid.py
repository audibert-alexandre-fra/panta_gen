"""Build the configs and the .slurm of the text2speech (adapter_decoder) grid search, and of a 1 GPU test run.

Grid: learning rate of the audio decoder x beta2 (weight decay fixed to the base value).
- configs: src/panta_gen/config/grid_text_to_speech/ (the training script reads the configs from src/panta_gen/config/)
- slurm: jean_zay_tts/grid_search/slurm/ (to submit from jean_zay_tts/, see launch_grid.sh)
- test: jean_zay_tts/grid_search/test_1gpu.slurm, base hyperparameters on a single GPU for 1 hour (OOM / speed check)

Usage (from anywhere): python3 build_grid.py
"""
import itertools
from pathlib import Path

import yaml

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
BASE_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / "config_instruct_multi_gpu_text_to_speech_3.yaml"
CONFIG_SUBFOLDER = "grid_text_to_speech"
FOLDER_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / CONFIG_SUBFOLDER
FOLDER_SLURM = CURRENT_PATH / "slurm"

LEARNING_RATES = {"5e-4": 5e-4, "1e-4": 1e-4, "5e-5": 5e-5, "2e-5": 2e-5, "1e-5": 1e-5}
BETAS2 = {"0.999": 0.999, "0.95": 0.95}  # 0.999: default value of AdamW

BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 4
NB_STEPS = 50000
STEPS_EVALUATE_SAVE = 5000
NB_WARMUP_STEPS = NB_STEPS // 10  # 10% of warmup
NB_SAMPLES_VAL = 256  # also the size of the train subset evaluated
EXPERIMENT_NAME = "text_to_speech_instruct_fp32_adapter_decoder_grid_search"

FOLDER_PARQUET = "/lustre/fsn1/projects/rech/oou/uid39ok/panta_gen/jean_zay_tts/data_parquet"
PARQUETS = [
    "audiocite_text2speech_split_1",
    "audiocite_text2speech_split_2",
    "audiocite_text2speech_split_3",
    "epac_text2speech",
    "mls_french_text2speech",
    "yodas2_fr000_text2speech",
    "yodas2_fr100_text2speech",
    "yodas2_fr101_text2speech",
    "yodas2_fr102_text2speech",
    "yodas2_fr103_text2speech",
]

# Base hyperparameters of the test run
TEST_LR_NAME = "5e-5"
TEST_BETA2_NAME = "0.999"
TEST_STEPS_EVALUATE = 500  # an evaluation (and a save of the best checkpoint) is done during the hour of test

SLURM_HEADER = """#!/bin/bash
{comment}
#SBATCH --job-name={job_name}
#SBATCH --nodes={nb_nodes}
#SBATCH --gres=gpu:{nb_gpus}
#SBATCH --ntasks-per-node={nb_gpus}
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time={time}
#SBATCH --output=./logs_slurm/grid_search/{name}.out
#SBATCH --error=./logs_slurm/grid_search/{name}.err
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/h100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p ./logs_slurm/grid_search ../src/panta_gen/training/checkpoints

srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py {config_name}
"""


def build_config(base_config: str, lr_name: str, beta2_name: str) -> dict:
    config = yaml.safe_load(base_config)
    training = config["training"]
    training["experiment_name"] = EXPERIMENT_NAME
    # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
    training["run_name"] = f"text_to_speech_instruct_fp32_adapter_decoder_lr_{lr_name}_beta2_{beta2_name}"
    lr = LEARNING_RATES[lr_name]
    training["learning_rate"] = lr
    training["learning_rate_adapter"] = lr
    training["learning_rate_decoder"] = lr
    training["beta2"] = BETAS2[beta2_name]
    training["batch_size"] = BATCH_SIZE
    training["gradient_accumulation_steps"] = GRADIENT_ACCUMULATION_STEPS
    training["nb_steps"] = NB_STEPS
    training["nb_warmup_steps"] = NB_WARMUP_STEPS
    training["steps_evaluate_model"] = STEPS_EVALUATE_SAVE
    training["steps_save_model"] = STEPS_EVALUATE_SAVE
    training["training_load_init"] = "instruct_fp32"
    training["log_training_steps"] = True
    config["datasets"]["nb_samples_val"] = NB_SAMPLES_VAL
    config["datasets"]["datasets"]["text2speech"]["paths"] = [f"{FOLDER_PARQUET}/{name}.parquet" for name in PARQUETS]
    return config


def main() -> None:
    base_config = BASE_CONFIG.read_text(encoding="utf-8")
    FOLDER_CONFIG.mkdir(parents=True, exist_ok=True)
    FOLDER_SLURM.mkdir(parents=True, exist_ok=True)
    for lr_name, beta2_name in itertools.product(LEARNING_RATES, BETAS2):
        name = f"lr_{lr_name}_beta2_{beta2_name}"
        config = build_config(base_config, lr_name, beta2_name)
        path_config = FOLDER_CONFIG / f"config_text_to_speech_adapter_decoder_{name}.yaml"
        path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path_slurm = FOLDER_SLURM / f"launch_{name}.slurm"
        path_slurm.write_text(
            SLURM_HEADER.format(
                comment=f"# Grid search text2speech (adapter_decoder): lr={lr_name} beta2={beta2_name}",
                job_name=f"TTS_{name}", nb_nodes=2, nb_gpus=4, time="20:00:00", name=name,
                config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
            ),
            encoding="utf-8",
        )
        print(f"{path_config}\n{path_slurm}")

    # Test run: base hyperparameters, single GPU, killed by the 1 hour time limit (no last checkpoint saved)
    config = build_config(base_config, TEST_LR_NAME, TEST_BETA2_NAME)
    config["training"]["experiment_name"] = "text_to_speech_test_1gpu"
    config["training"]["run_name"] = "text_to_speech_test_1gpu"
    config["training"]["steps_evaluate_model"] = TEST_STEPS_EVALUATE
    config["training"]["steps_save_model"] = NB_STEPS + 1
    path_config = FOLDER_CONFIG / "config_text_to_speech_test_1gpu.yaml"
    path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path_slurm = CURRENT_PATH / "test_1gpu.slurm"
    path_slurm.write_text(
        SLURM_HEADER.format(
            comment="# Test text2speech on 1 GPU for 1 hour (OOM / speed): base hyperparameters of the grid",
            job_name="TTS_test_1gpu", nb_nodes=1, nb_gpus=1, time="01:00:00", name="test_1gpu",
            config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
        ),
        encoding="utf-8",
    )
    print(f"{path_config}\n{path_slurm}")


if __name__ == "__main__":
    main()
