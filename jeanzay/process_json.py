import logging
from pathlib import Path
from panta_gen.data_processing.process_json import process_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from time import time
import argparse

# ==========================
logging.basicConfig(
    level=logging.DEBUG,                        # Niveau le plus verbeux : DEBUG, INFO, WARNING, ERROR, CRITICAL
    format="%(asctime)s | %(levelname)s | %(message)s",  # Format lisible avec timestamp
    handlers=[
        logging.StreamHandler()  # Envoie les logs vers stdout/stderr (donc dans .out ou .err)
    ]
)


def process_json_path(path_data: str) -> None:
    config = read_config(Path("config_data.yaml"))
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )

    start_time = time()
    process_json(json_path=Path(path_data).name + ".json", processor=processor, name_json=Path(path_data).name + "_processed")
    print("====== TIME ======")
    print(time() - start_time)


if __name__ == '__main__':
    # parser = argparse.ArgumentParser(description="Process json file to check if everything is ok")
    # parser.add_argument(
    #     "path_data",
    #     type=str,
    # )
    # args = parser.parse_args()
    # process_json_path(args.path_data)
    current_dir = Path(__file__).parent
    for json_file in current_dir.glob("*.json"):
        process_json_path(json_file.stem)