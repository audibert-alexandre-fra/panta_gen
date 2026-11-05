"""Build the configs and the .slurm of the speech2text (adapter_decoder) grid search, and of a 1 GPU test run.

Grid: learning rate of the audio adapter (the only part trained in speech2text with adapter_decoder:
the llm, whisper and the decoders are frozen). beta2 and weight decay fixed to the base values.
- configs: src/panta_gen/config/grid_speech_to_text/ (the training script reads the configs from src/panta_gen/config/)
- slurm: jean_zay_stt/grid_search/slurm/ (to submit from jean_zay_stt/, see launch_grid.sh)
- test: jean_zay_stt/grid_search/test_1gpu.slurm, base hyperparameters on a single GPU for 15 min (OOM / speed check)

Batch: batch_size is the batch per GPU and per step, cut in sub-batches of batch_size // gradient_accumulation_steps
-> 32 per GPU (sub-batches of 4 x 8 accumulation) x 8 GPU = 256 per step.
30000 steps = ~2.2 epochs of the 3.47M examples. At ~3.1 s/step (test 1 GPU) a run does ~23k steps in 20h:
the best run is continued afterwards (continue_training from the _last checkpoint, saved every STEPS_EVALUATE_SAVE steps).

Usage (from anywhere): python3 build_grid.py
"""
from pathlib import Path

import yaml

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
BASE_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / "config_instruct_multi_gpu_speech_to_text_4.yaml"
CONFIG_SUBFOLDER = "grid_speech_to_text"
FOLDER_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / CONFIG_SUBFOLDER
FOLDER_SLURM = CURRENT_PATH / "slurm"

LEARNING_RATES = {"1e-5": 1e-5, "3e-5": 3e-5, "1e-4": 1e-4, "3e-4": 3e-4, "1e-3": 1e-3, "3e-3": 3e-3}
BETA2 = 0.999  # default value of AdamW

BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 8
BATCH_SIZE_VAL = 4
NB_STEPS = 30000
STEPS_EVALUATE_SAVE = 2500  # also the _last checkpoint (model + optimizers) to continue the run killed by the 20h time limit
NB_WARMUP_STEPS = NB_STEPS // 20  # 5% of warmup
NB_SAMPLES_VAL = 256  # also the size of the train subset evaluated
EXPERIMENT_NAME = "speech_to_text_instruct_fp32_adapter_decoder_grid_search"

FOLDER_PARQUET = "/lustre/fsn1/projects/rech/oou/uid39ok/panta_gen/jean_zay_stt/data_parquet"
PARQUETS = [
    "audiocite_speech2text",
    "epac_speech2text",
    "mls_french_speech2text",
    "yodas2_fr000_speech2text",
    "yodas2_fr100_speech2text",
    "yodas2_fr101_speech2text",
    "yodas2_fr102_speech2text",
    "yodas2_fr103_speech2text",
]

# Base hyperparameters of the test run
TEST_LR_NAME = "3e-4"
TEST_STEPS_EVALUATE = 100  # an evaluation (and a save of the best checkpoint) is done during the test

SLURM_HEADER = """#!/bin/bash
{comment}
#SBATCH --job-name={job_name}
#SBATCH --nodes={nb_nodes}
#SBATCH --gres=gpu:{nb_gpus}
#SBATCH --ntasks-per-node={nb_gpus}
#SBATCH --cpus-per-task={nb_cpus}
#SBATCH --hint=nomultithread
#SBATCH --time={time}
{qos}#SBATCH --output=./logs_slurm/grid_search/{name}.out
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


def build_config(base_config: str, lr_name: str) -> dict:
    config = yaml.safe_load(base_config)
    training = config["training"]
    training["experiment_name"] = EXPERIMENT_NAME
    # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
    training["run_name"] = f"speech_to_text_instruct_fp32_adapter_decoder_lr_{lr_name}_beta2_{BETA2}"
    # Only learning_rate_adapter is used (audio adapter), the others are set to the same value to avoid ambiguity
    lr = LEARNING_RATES[lr_name]
    training["learning_rate"] = lr
    training["learning_rate_adapter"] = lr
    training["learning_rate_decoder"] = lr
    training["beta2"] = BETA2
    training["batch_size"] = BATCH_SIZE
    training["gradient_accumulation_steps"] = GRADIENT_ACCUMULATION_STEPS
    training["batch_size_val"] = BATCH_SIZE_VAL
    training["nb_steps"] = NB_STEPS
    training["nb_warmup_steps"] = NB_WARMUP_STEPS
    training["steps_evaluate_model"] = STEPS_EVALUATE_SAVE
    training["steps_save_model"] = STEPS_EVALUATE_SAVE
    training["training_load_init"] = "instruct_fp32"
    training["log_training_steps"] = True
    config["datasets"]["nb_samples_val"] = NB_SAMPLES_VAL
    # The base config names the speech2text dataset "text2speech" (only the task field matters)
    dataset = next(iter(config["datasets"]["datasets"].values()))
    assert dataset["task"] == "speech2text"
    dataset["paths"] = [f"{FOLDER_PARQUET}/{name}.parquet" for name in PARQUETS]
    return config


def main() -> None:
    base_config = BASE_CONFIG.read_text(encoding="utf-8")
    FOLDER_CONFIG.mkdir(parents=True, exist_ok=True)
    FOLDER_SLURM.mkdir(parents=True, exist_ok=True)
    for lr_name in LEARNING_RATES:
        name = f"lr_{lr_name}"
        config = build_config(base_config, lr_name)
        path_config = FOLDER_CONFIG / f"config_speech_to_text_adapter_decoder_{name}.yaml"
        path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path_slurm = FOLDER_SLURM / f"launch_{name}.slurm"
        path_slurm.write_text(
            SLURM_HEADER.format(
                comment=f"# Grid search speech2text (adapter_decoder): lr_adapter={lr_name}",
                job_name=f"STT_{name}", nb_nodes=2, nb_gpus=4, nb_cpus=8, time="20:00:00", qos="", name=name,
                config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
            ),
            encoding="utf-8",
        )
        print(f"{path_config}\n{path_slurm}")

    # Test run: base hyperparameters, single GPU, killed by the 15 min time limit (no last checkpoint saved)
    # 16 cpus: the RAM of the job is proportional to the cpus, 8 cpus (40 GB) is not enough to save the best checkpoint
    config = build_config(base_config, TEST_LR_NAME)
    config["training"]["experiment_name"] = "speech_to_text_test_1gpu"
    config["training"]["run_name"] = "speech_to_text_test_1gpu"
    config["training"]["steps_evaluate_model"] = TEST_STEPS_EVALUATE
    config["training"]["steps_save_model"] = NB_STEPS + 1
    path_config = FOLDER_CONFIG / "config_speech_to_text_test_1gpu.yaml"
    path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path_slurm = CURRENT_PATH / "test_1gpu.slurm"
    path_slurm.write_text(
        SLURM_HEADER.format(
            comment="# Test speech2text on 1 GPU for 15 min (OOM / speed): base hyperparameters of the grid\n"
                    "# To submit from jean_zay_stt/: sbatch grid_search/test_1gpu.slurm",
            job_name="STT_test_1gpu", nb_nodes=1, nb_gpus=1, nb_cpus=16, time="00:15:00",
            qos="#SBATCH --qos=qos_gpu_h100-dev\n", name="test_1gpu",
            config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
        ),
        encoding="utf-8",
    )
    print(f"{path_config}\n{path_slurm}")


if __name__ == "__main__":
    main()
