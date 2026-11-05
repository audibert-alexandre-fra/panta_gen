"""Build the configs to finish the best runs of the speech2text grid search (stopped by the time limit around 22k steps).

Each run continues from <run_name>_last (model: .safetensors, optimizers/schedulers/steps: .pt) up to nb_steps. The run
name does not change: the checkpoints of the run keep being updated, and a job can be resubmitted if it is stopped again.
The configs are in src/panta_gen/config/grid_speech_to_text/ (suffix _resume), used by launch_resume_best.slurm.

Usage (from anywhere): python3 build_resume.py
"""
from pathlib import Path

import yaml

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
FOLDER_CONFIG = ROOT_REPO / "src" / "panta_gen" / "config" / "grid_speech_to_text"

BEST_RUNS = ["lr_3e-4", "lr_1e-3", "lr_1e-4"]


def main() -> None:
    for name in BEST_RUNS:
        path_grid_config = FOLDER_CONFIG / f"config_speech_to_text_adapter_decoder_{name}.yaml"
        config = yaml.safe_load(path_grid_config.read_text(encoding="utf-8"))
        training = config["training"]
        # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
        training["init_model"]["name"] = f'{training["run_name"]}_wd_{training["weight_decay"]}_last'
        training["init_model"]["from_scratch"] = False
        training["continue_training"] = True
        path_config = FOLDER_CONFIG / f"config_speech_to_text_adapter_decoder_{name}_resume.yaml"
        path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(path_config)


if __name__ == "__main__":
    main()
