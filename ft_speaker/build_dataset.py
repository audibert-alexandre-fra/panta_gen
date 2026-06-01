import argparse
from pathlib import Path

from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.pre_tokenize.pre_tokenize import process_all_dataset
from panta_gen.pre_tokenize.pre_tokenize_fixed_voice import process_all_dataset_fixed_voice
from panta_gen.read_config import read_config


def process_data(config_file: str) -> None:
    current_path = Path(__file__).resolve().parent
    config = str( current_path / config_file)
    config = read_config(config)
    process_all_dataset_fixed_voice(config, instruct=True, speaker_tokens=SPEAKER_TOKENS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process dataset with config file")
    parser.add_argument(
        "config_file",
        type=str,
    )
    args = parser.parse_args()
    process_data(args.config_file)