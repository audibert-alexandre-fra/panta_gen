

import os
from pathlib import Path

from panta_gen.pre_tokenize.pre_tokenize import process_all_dataset
from panta_gen.read_config import read_config


def test_build_all_pre_tokenzied():
    current_path = Path(__file__).resolve().parent
    config = read_config(str(current_path / "config_test_tokenized.yaml"))
    names_dataset = list(config["datasets"]['datasets'].keys())
    for name in names_dataset:
        name = name + ".parquet"
        if os.path.exists(name):
            os.remove(name)
    process_all_dataset(config)
    for name in names_dataset:
        name = name + ".parquet"
        if os.path.exists(name):
            os.remove(name)
        else:
            assert False, f"Dataset {name} not found"



if __name__ == '__main__':
    test_build_all_pre_tokenzied()