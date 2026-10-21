import argparse
from pathlib import Path

import pyarrow.parquet as pq

from panta_gen.data_processing.base_dataset import Modalities, dict_task_name_available_task
from panta_gen.pre_tokenize.pre_tokenize import process_all_dataset
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


def process_data(config_file: str) -> None:
    current_path = Path(__file__).resolve().parent
    config = read_config(str(current_path / config_file))
    # Relative json paths are relative to this folder
    for dataset_info in config["datasets"]["datasets"].values():
        dataset_info["paths"] = [str(current_path / path) for path in dataset_info["paths"]]
    process_all_dataset(config, instruct=True)
    check_latent_pictos(config)


def check_latent_pictos(config: dict) -> None:
    """ Each input picto must be [IMG] x nb_tokens_per_picto + [IMG_END] in the written parquets """
    assert config["model"].get("picto_input_mode", "latent") == "latent"
    processor = PantaProcessor(
        audio_tokenizer=None,
        text_model_name=config["model"]["text_model"]["name"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"],
    )
    img = processor.tokenizer(["[IMG]"])["input_ids"][0][1]
    img_end = processor.tokenizer(["[IMG_END]"])["input_ids"][0][1]
    for dataset_name, dataset_info in config["datasets"]["datasets"].items():
        if Modalities.PICTO_INPUT not in dict_task_name_available_task[dataset_info["task"]].value.inputs:
            continue
        rows = pq.read_table(f"{dataset_name}.parquet", columns=["input_ids", "pictos_path_input"]).to_pylist()
        for i, row in enumerate(rows):
            pictos = row["pictos_path_input"][0] if isinstance(row["pictos_path_input"][0], list) else row["pictos_path_input"]
            assert row["input_ids"].count(img) == processor.nb_tokens_per_picto * len(pictos), f"{dataset_name} row {i}: [IMG] count"
            assert row["input_ids"].count(img_end) == len(pictos), f"{dataset_name} row {i}: [IMG_END] count"
        print(f"[CHECK OK] {dataset_name}.parquet: {len(rows)} rows, latent pictos", flush=True)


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
