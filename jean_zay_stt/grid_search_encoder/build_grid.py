"""Build the configs and the .slurm of the speech2text (encoder_decoder) learning rate grid search, and its short test.

The last layers of the Whisper encoder and the audio adapter are finetuned for about one epoch (~13 540 steps of 256
samples), from the best checkpoint of the adapter_decoder grid search. beta2 and weight decay are the ones of this checkpoint.
- configs: src/panta_gen/config/grid_speech_to_text_encoder/ (the training script reads the configs from src/panta_gen/config/)
- slurm: jean_zay_stt/grid_search_encoder/slurm/ (to submit from jean_zay_stt/, see launch_grid.sh)

Usage (from anywhere): python3 build_grid.py
"""
from pathlib import Path

import yaml

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
BASE_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / "grid_speech_to_text" / "config_speech_to_text_adapter_decoder_lr_3e-4.yaml"
CONFIG_SUBFOLDER = "grid_speech_to_text_encoder"
FOLDER_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / CONFIG_SUBFOLDER
FOLDER_SLURM = CURRENT_PATH / "slurm"
FOLDER_LOGS = "./logs_slurm/grid_search_encoder"

LEARNING_RATES = {"1e-6": 1e-6, "2e-6": 2e-6, "5e-6": 5e-6}
BETA2 = 0.999
WEIGHT_DECAY = 0.01
MIN_LEARNING_RATE = 1e-7
INIT_MODEL = "speech_to_text_instruct_fp32_adapter_decoder_lr_3e-4_beta2_0.999_wd_0.01_best"
NB_SAMPLES_VAL = 256  # also the size of the train subset evaluated

NB_STEPS = 13500
NB_WARMUP_STEPS = 1000
STEPS_EVALUATE_SAVE = 2000
EXPERIMENT_NAME = "speech_to_text_instruct_fp32_encoder_decoder_grid_search"

# Short test on 1 GPU (same batch per GPU as the grid): speed and peak memory, logged every 50 steps, with the highest
# learning rate of the grid. 16 cpus give enough RAM for the checkpoint save at the end.
TEST_LEARNING_RATE = "5e-6"
TEST_NB_STEPS = 300
TEST_NB_WARMUP_STEPS = 20
TEST_EXPERIMENT_NAME = "speech_to_text_instruct_fp32_encoder_decoder_test"

SLURM_TEMPLATE = """#!/bin/bash
# {description}
# To submit from jean_zay_stt/
#SBATCH --job-name={job_name}
#SBATCH --nodes={nb_nodes}
#SBATCH --gres=gpu:{nb_gpus}
#SBATCH --ntasks-per-node={nb_gpus}
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time={time}
{qos}#SBATCH --output={folder_logs}/{name}.out
#SBATCH --error={folder_logs}/{name}.err
#SBATCH --open-mode=append
#SBATCH --account=oou@h100
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END
#SBATCH --constraint=h100

module purge
module load arch/h100

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p {folder_logs} ../src/panta_gen/training/checkpoints

srun uv run python -u ../src/panta_gen/training/training_multi_gpu_pre_tokenize.py {config_name}
"""


def build_config(base_config: str, experiment_name: str, run_name: str, lr: float, nb_steps: int, nb_warmup_steps: int, steps_evaluate_save: int, log_training_steps: bool) -> dict:
    config = yaml.safe_load(base_config)
    training = config["training"]
    training["experiment_name"] = experiment_name
    # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
    training["run_name"] = run_name
    training["training_type"] = "encoder_decoder"
    training["learning_rate"] = lr
    training["learning_rate_adapter"] = lr
    training["learning_rate_decoder"] = lr
    training["min_learning_rate"] = MIN_LEARNING_RATE
    training["beta2"] = BETA2
    training["weight_decay"] = WEIGHT_DECAY
    training["nb_steps"] = nb_steps
    training["nb_warmup_steps"] = nb_warmup_steps
    training["steps_evaluate_model"] = steps_evaluate_save
    training["steps_save_model"] = steps_evaluate_save
    training["log_training_steps"] = log_training_steps
    training["init_model"] = {"from_scratch": False, "name": INIT_MODEL}
    training["continue_training"] = False
    config["datasets"]["nb_samples_val"] = NB_SAMPLES_VAL
    return config


def write_run(config: dict, name: str, description: str, job_name: str, time: str, qos: str, nb_nodes: int = 2, nb_gpus: int = 4) -> None:
    path_config = FOLDER_CONFIG / f"config_speech_to_text_encoder_decoder_{name}.yaml"
    path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path_slurm = FOLDER_SLURM / f"launch_{name}.slurm"
    path_slurm.write_text(
        SLURM_TEMPLATE.format(
            description=description,
            job_name=job_name,
            nb_nodes=nb_nodes,
            nb_gpus=nb_gpus,
            time=time,
            qos=qos,
            folder_logs=FOLDER_LOGS,
            name=name,
            config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
        ),
        encoding="utf-8",
    )
    print(f"{path_config}\n{path_slurm}")


def main() -> None:
    base_config = BASE_CONFIG.read_text(encoding="utf-8")
    FOLDER_CONFIG.mkdir(parents=True, exist_ok=True)
    FOLDER_SLURM.mkdir(parents=True, exist_ok=True)
    for lr_name, lr in LEARNING_RATES.items():
        name = f"lr_{lr_name}"
        config = build_config(
            base_config=base_config,
            experiment_name=EXPERIMENT_NAME,
            run_name=f"speech_to_text_instruct_fp32_encoder_decoder_lr_{lr_name}_beta2_{BETA2}",
            lr=lr,
            nb_steps=NB_STEPS,
            nb_warmup_steps=NB_WARMUP_STEPS,
            steps_evaluate_save=STEPS_EVALUATE_SAVE,
            log_training_steps=False,
        )
        write_run(
            config=config,
            name=name,
            description=f"Grid search speech2text (encoder_decoder): lr={lr_name} beta2={BETA2} weight_decay={WEIGHT_DECAY}",
            job_name=f"STT_enc_{name}",
            time="20:00:00",
            qos="",
        )
    # The evaluation and the saves are only done at step 0 and at the end of the test
    config = build_config(
        base_config=base_config,
        experiment_name=TEST_EXPERIMENT_NAME,
        run_name=f"speech_to_text_instruct_fp32_encoder_decoder_test_lr_{TEST_LEARNING_RATE}",
        lr=LEARNING_RATES[TEST_LEARNING_RATE],
        nb_steps=TEST_NB_STEPS,
        nb_warmup_steps=TEST_NB_WARMUP_STEPS,
        steps_evaluate_save=NB_STEPS,
        log_training_steps=True,
    )
    write_run(
        config=config,
        name="test",
        description=f"Test speech2text (encoder_decoder) on 1 GPU and {TEST_NB_STEPS} steps: speed and peak memory",
        job_name="STT_enc_test",
        time="00:45:00",
        qos="#SBATCH --qos=qos_gpu_h100-dev\n",
        nb_nodes=1,
        nb_gpus=1,
    )


if __name__ == "__main__":
    main()
