import argparse
import logging
from pathlib import Path
from time import time

from panta_gen.data_processing.process_json import process_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

# ==========================
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

CURRENT_DIR = Path(__file__).resolve().parent


def process_json_path(name: str, config_file: str) -> None:
    config = read_config(CURRENT_DIR / config_file)
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]
    )

    start_time = time()
    process_json(
        json_path=str(CURRENT_DIR / (name + ".json")),
        processor=processor,
        name_json=str(CURRENT_DIR / (name + "_processed"))
    )
    print("====== TIME ======")
    print(time() - start_time)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Remove invalid samples from a Panta JSON")
    parser.add_argument("name", type=str, nargs="?", default="panta_instruct", help="JSON name without extension")
    parser.add_argument("--config", type=str, default="config_instruct_pre_tokenize.yaml")
    args = parser.parse_args()
    process_json_path(args.name, args.config)
