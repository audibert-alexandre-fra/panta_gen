""" Download the picto2text HF datasets and convert them to the Panta JSON format.

For each audibeal74/panta_*_final_dataset_picto dataset:
    1. keep the rows with valide == 1 and filter_picto_text == 1
    2. write `<name>.json` with the keys expected by the picto2text collates: pictos_path_input, text_output
       (pictos from the `pictos` column, the reviewed version, not `picto` which is the seed)
    3. clean it with process_json -> `<name>_processed.json`
Propicto/propicto-commonvoice (train split only, validation/test are kept for evaluation) has no filter columns and
stores the pictos as a string "[8476, 36505, ...]".
The ARASAAC lexicon (arasaac-lexicon-multi_processed.json, built by process_data_training/process_dataset_benoit.py)
is already processed, only its stats are computed.
Stats of every step are written in `stats_picto2text.json`.
"""
import argparse
import ast
import json
import logging
import os
import statistics
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from datasets.data_files import EmptyDatasetError

from panta_gen.data_processing.process_json import process_json
from panta_gen.data_processing.utils import read_json, save_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

CURRENT_DIR = Path(__file__).resolve().parent

DATASETS = [
    ("audibeal74/panta_cosmopedia_final_dataset_picto", "train"),
    ("audibeal74/panta_gutenberg_final_dataset_picto", "train"),
    ("audibeal74/panta_synthetic_final_dataset_picto", "train"),
    ("audibeal74/panta_tatoeba_final_dataset_picto", "train"),
    ("audibeal74/panta_vikidia_final_dataset_picto", "train"),
    ("audibeal74/panta_wikipedia_final_dataset_picto", "train"),
    ("audibeal74/panta_wikilivres_final_dataset_picto", "train"),
    ("Propicto/propicto-commonvoice", "train"),
]
NO_FILTER_DATASETS = ("Propicto/propicto-commonvoice",)
LOCAL_JSONS = ("arasaac-lexicon-multi_processed.json",)
COLUMNS = ["text", "pictos", "valide", "filter_picto_text", "filter_picto_text_rescued"]


def to_picto_path(pictos: list[str]) -> list[str]:
    """ Same format as the other Panta JSON: '1234.png' """
    pictos = [str(picto) for picto in pictos]
    return [picto if picto.endswith(".png") else picto + ".png" for picto in pictos if picto != ""]


def describe(values: list[int]) -> dict:
    if len(values) == 0:
        return {}
    return {
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def json_stats(samples: list[dict]) -> dict:
    pictos = [picto for sample in samples for picto in sample["pictos_path_input"]]
    texts = [sample["text_output"] for sample in samples]
    return {
        "nb_samples": len(samples),
        "nb_duplicated_texts": len(texts) - len(set(texts)),
        "nb_words": describe([len(text.split()) for text in texts]),
        "nb_pictos": describe([len(sample["pictos_path_input"]) for sample in samples]),
        "nb_unique_pictos": len(set(pictos)),
    }


def prepare_dataset(repo_id: str, split: str, processor: PantaProcessor) -> tuple[dict, set[str]]:
    name = Path(repo_id).name
    if repo_id in NO_FILTER_DATASETS:
        dataset = load_dataset(repo_id, split=split, token=os.getenv("TOKEN_HF"))
        # Some rows have no pictos (None), they are dropped
        samples = [
            {"pictos_path_input": to_picto_path(ast.literal_eval(row["pictos"])), "text_output": row["text"]}
            for row in dataset if row["pictos"] is not None
        ]
        raw_path = CURRENT_DIR / name
        save_json(str(raw_path), samples)
        processed = process_json(json_path=str(raw_path) + ".json", processor=processor, name_json=str(CURRENT_DIR / (name + "_processed")))
        stats = {
            "nb_rows_hf": len(dataset),
            "nb_no_pictos": len(dataset) - len(samples),
            "after_filters": json_stats(samples),
            "after_process_json": json_stats(processed),
            "nb_removed_by_process_json": len(samples) - len(processed),
        }
        return stats, {picto for sample in processed for picto in sample["pictos_path_input"]}

    dataset = load_dataset(repo_id, split=split, token=os.getenv("TOKEN_HF")).select_columns(COLUMNS)

    filters = Counter()
    samples = []
    for row in dataset:
        filters["valide"] += row["valide"] == 1
        filters["filter_picto_text"] += row["filter_picto_text"] == 1
        filters["filter_picto_text_rescued"] += row["filter_picto_text_rescued"] == 1
        if row["valide"] != 1 or row["filter_picto_text"] != 1:
            continue
        filters["filter_picto_text_rescued_kept"] += row["filter_picto_text_rescued"] == 1
        samples.append({"pictos_path_input": to_picto_path(row["pictos"]), "text_output": row["text"]})

    raw_path = CURRENT_DIR / name
    save_json(str(raw_path), samples)
    processed = process_json(json_path=str(raw_path) + ".json", processor=processor, name_json=str(CURRENT_DIR / (name + "_processed")))

    stats = {
        "nb_rows_hf": len(dataset),
        "nb_valide": filters["valide"],
        "nb_filter_picto_text": filters["filter_picto_text"],
        "nb_filter_picto_text_rescued": filters["filter_picto_text_rescued"],
        "after_filters": json_stats(samples),
        "nb_rescued_kept": filters["filter_picto_text_rescued_kept"],
        "after_process_json": json_stats(processed),
        "nb_removed_by_process_json": len(samples) - len(processed),
    }
    unique_pictos = {picto for sample in processed for picto in sample["pictos_path_input"]}
    return stats, unique_pictos


def prepare(config_file: str) -> None:
    config = read_config(CURRENT_DIR / config_file)
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]
    )

    all_stats = {}
    all_pictos = set()
    for repo_id, split in DATASETS:
        print(f"===== {repo_id} =====")
        try:
            stats, unique_pictos = prepare_dataset(repo_id, split, processor)
        except EmptyDatasetError as e:
            print(f"Skipped, no data on the hub: {e}")
            all_stats[Path(repo_id).name] = {"error": "no data files on the hub"}
            continue
        all_stats[Path(repo_id).name] = stats
        all_pictos |= unique_pictos
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    for json_name in LOCAL_JSONS:
        samples = read_json(str(CURRENT_DIR / json_name))
        all_stats[Path(json_name).stem] = {"after_process_json": json_stats(samples)}
        all_pictos |= {picto for sample in samples for picto in sample["pictos_path_input"]}

    done = [stats for stats in all_stats.values() if "error" not in stats]
    all_stats["total"] = {
        "nb_rows_hf": sum(stats["nb_rows_hf"] for stats in done if "nb_rows_hf" in stats),
        "nb_samples_after_process_json": sum(stats["after_process_json"]["nb_samples"] for stats in done),
        "nb_unique_pictos": len(all_pictos),
    }
    print(json.dumps(all_stats["total"], indent=2, ensure_ascii=False))
    save_json(str(CURRENT_DIR / "stats_picto2text"), all_stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert the picto2text HF datasets into Panta JSON")
    parser.add_argument("--config", type=str, default="config_instruct_pre_tokenize.yaml")
    args = parser.parse_args()
    prepare(args.config)
