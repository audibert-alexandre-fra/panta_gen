import logging
from pathlib import Path
from panta_gen.data_processing.process_json import process_json
from time import time
import argparse

# ==========================
logging.basicConfig(
    level=logging.INFO,                        # DEBUG logs every rejected sample, too verbose for ~1M samples
    format="%(asctime)s | %(levelname)s | %(message)s",  # Format lisible avec timestamp
    handlers=[
        logging.StreamHandler()  # Envoie les logs vers stdout/stderr (donc dans .out ou .err)
    ]
)


def process_json_path(json_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time()
    # The processor is only used to validate pictos: text2speech JSONs (text_input + speech_path_output) don't need it
    process_json(json_path=str(json_path), processor=None, name_json=str(output_dir / (json_path.stem + "_processed")))
    print("====== TIME ======")
    print(time() - start_time)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("json_paths", nargs="*", type=Path, help="JSON to process (default: every *.json in data_json/)")
    parser.add_argument("--output_dir", type=Path, default=Path(__file__).parent / "data_json_processed")
    args = parser.parse_args()

    json_paths = args.json_paths or sorted((Path(__file__).parent / "data_json").glob("*.json"))
    for json_file in json_paths:
        print(f"====== {json_file} ======")
        process_json_path(json_file, args.output_dir)
