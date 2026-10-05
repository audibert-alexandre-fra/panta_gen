"""Pre-tokenize every dataset of ``config_data.yaml`` into parquet, one process per dataset.

Usage:
    python build_dataset.py                      # all datasets
    python build_dataset.py --datasets gute_...  # only some datasets (names from the yaml)
    python build_dataset.py --task picto2text --picto-input-mode id  # picto2text datasets, pictos as picto id placeholders

Environment variables: MAX_WORKERS (default 11), OUTPUT_DIR (default ./pretokenized).
"""
import argparse
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

current_path = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", current_path / "pretokenized"))
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", 11))


def build_one(dataset_name: str, dataset_info: dict, model_config: dict, instruct: bool, picto_input_mode: str) -> tuple[str, float]:
    import torch
    from panta_gen.data_processing.base_dataset import Modalities, dict_task_name_available_task
    from panta_gen.pre_tokenize.pre_tokenize import pre_tokenize
    from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
    from panta_gen.processor.base_processor import PantaProcessor

    torch.set_num_threads(1)
    start = time.time()
    task = dict_task_name_available_task[dataset_info["task"]]
    # BiCodec is only needed when speech is an output of the task
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu") if Modalities.SPEECH in task.value.outputs else None
    processor = PantaProcessor(
        audio_tokenizer=audio_tokenizer,
        text_model_name=model_config["text_model"]["name"],
        nb_tokens_per_picto=model_config["nb_tokens_per_picto"],
        picto_input_mode=picto_input_mode,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(OUTPUT_DIR)  # pre_tokenize writes <dataset_name>.parquet in the cwd
    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=list(set(dataset_info["paths"])),  # list set to remove duplicates
        processor=processor,
        device="cpu",
        instruct=instruct,
    )
    return dataset_name, time.time() - start


def main() -> None:
    from panta_gen.read_config import read_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of dataset names to build")
    parser.add_argument("--task", default=None, help="Only build the datasets of this task (e.g. picto2text)")
    parser.add_argument("--picto-input-mode", default="latent", choices=["latent", "id"],
                        help="Input pictos as images ([IMG] tokens) or as picto id placeholders (picto id embedding)")
    args = parser.parse_args()

    config = read_config(str(current_path / "config_data.yaml"))
    assert config["model"]["nb_tokens_per_picto"] == 4
    datasets = config["datasets"]["datasets"]  # yaml keys are unique by construction
    names = args.datasets if args.datasets else list(datasets.keys())
    unknown = [n for n in names if n not in datasets]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    if args.task is not None:
        names = [n for n in names if datasets[n]["task"] == args.task]
        if not names:
            raise ValueError(f"No dataset for task {args.task}")

    print(f"{len(names)} datasets, {min(MAX_WORKERS, len(names))} workers, picto input mode {args.picto_input_mode}, output in {OUTPUT_DIR}", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=get_context("spawn")) as pool:
        futures = {
            pool.submit(build_one, name, datasets[name], config["model"], True, args.picto_input_mode): name for name in names
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                _, seconds = future.result()
                print(f"[OK] {name} ({seconds:.0f}s)", flush=True)
            except Exception:
                failures.append(name)
                print(f"[FAIL] {name}\n{traceback.format_exc()}", flush=True)
    if failures:
        raise SystemExit(f"Failed: {failures}")


if __name__ == "__main__":
    main()
