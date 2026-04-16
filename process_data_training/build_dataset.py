from pathlib import Path

from panta_gen.pre_tokenize.pre_tokenize import process_all_dataset
from panta_gen.read_config import read_config

current_path = Path(__file__).resolve().parent
config = str( current_path / "config_data.yaml")
config = read_config(config)
process_all_dataset(config, instruct=True)