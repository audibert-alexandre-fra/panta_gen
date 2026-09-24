import argparse
from pathlib import Path

from panta_gen.pre_tokenize.pre_tokenize import process_all_dataset
from panta_gen.read_config import read_config


def process_data(config_file: str) -> None:
    current_path = Path(__file__).resolve().parent
    config = read_config(str(current_path / config_file))
    # Relative json paths are relative to this folder
    for dataset_info in config["datasets"]["datasets"].values():
        dataset_info["paths"] = [str(current_path / path) for path in dataset_info["paths"]]
    process_all_dataset(config, instruct=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process dataset with config file")
    parser.add_argument(
        "config_file",
        type=str,
        nargs="?",
        default="config_instruct_pre_tokenize.yaml"
    )
    args = parser.parse_args()
    process_data(args.config_file)
