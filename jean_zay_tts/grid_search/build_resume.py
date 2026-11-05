"""Build the configs and the .slurm to finish the best runs of the text2speech grid search (stopped by the time limit).

Each run continues from <run_name>_last (model: .safetensors, optimizers/schedulers/steps: .pt) up to nb_steps. The run
name does not change: the checkpoints of the run keep being updated, and a job can be resubmitted if it is stopped again.
- configs: src/panta_gen/config/grid_text_to_speech/ (same folder as the configs of the grid, suffix _resume)
- slurm: jean_zay_tts/grid_search/slurm_resume/ (to submit from jean_zay_tts/, see launch_resume.sh)

Usage (from anywhere): python3 build_resume.py
"""
from pathlib import Path

import yaml

from build_grid import CONFIG_SUBFOLDER, FOLDER_CONFIG, SLURM_HEADER

CURRENT_PATH = Path(__file__).resolve().parent
FOLDER_SLURM = CURRENT_PATH / "slurm_resume"

BEST_RUNS = ["lr_1e-4_beta2_0.95", "lr_5e-5_beta2_0.999", "lr_5e-5_beta2_0.95"]


def build_config(path_grid_config: Path) -> dict:
    config = yaml.safe_load(path_grid_config.read_text(encoding="utf-8"))
    training = config["training"]
    # The training script adds "_wd_<weight_decay>" to the run name (mlflow run and saved checkpoints)
    training["init_model"]["name"] = f'{training["run_name"]}_wd_{training["weight_decay"]}_last'
    training["init_model"]["from_scratch"] = False
    training["continue_training"] = True
    return config


def main() -> None:
    FOLDER_SLURM.mkdir(parents=True, exist_ok=True)
    for name in BEST_RUNS:
        config = build_config(FOLDER_CONFIG / f"config_text_to_speech_adapter_decoder_{name}.yaml")
        path_config = FOLDER_CONFIG / f"config_text_to_speech_adapter_decoder_{name}_resume.yaml"
        path_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path_slurm = FOLDER_SLURM / f"launch_resume_{name}.slurm"
        path_slurm.write_text(
            SLURM_HEADER.format(
                comment=f"# Finish the text2speech grid search run (adapter_decoder): {name}",
                job_name=f"TTS_resume_{name}", nb_nodes=2, nb_gpus=4, time="20:00:00", name=f"resume_{name}",
                config_name=f"{CONFIG_SUBFOLDER}/{path_config.name}",
            # Keep the logs of the previous job if the run is resubmitted
            ).replace("#SBATCH --constraint=h100\n", "#SBATCH --constraint=h100\n#SBATCH --open-mode=append\n"),
            encoding="utf-8",
        )
        print(f"{path_config}\n{path_slurm}")


if __name__ == "__main__":
    main()
