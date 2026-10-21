"""Pre-tokenize every dataset of ``config_data.yaml`` into parquet, one process per dataset.

Usage:
    python build_dataset.py                      # all datasets
    python build_dataset.py --datasets gute_...  # only some datasets (names from the yaml)
    python build_dataset.py --task picto2text --picto-input-mode id  # picto2text datasets, pictos as picto id placeholders
    python build_dataset.py --task picto2text --split-largest 4  # the largest dataset is built as 4 shards in parallel, then merged
    python build_dataset.py --config config_data_diverse.yaml  # another dataset config (default config_data.yaml)

Environment variables: MAX_WORKERS (default 11), OUTPUT_DIR (default ./pretokenized).
"""
import argparse
import json
import os
import shutil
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


def split_dataset(name: str, dataset_info: dict, nb_shards: int) -> list[tuple[str, dict]]:
    """ Split the json samples of a dataset in nb_shards contiguous shards (order kept for the merge) """
    samples = [sample for path in list(set(dataset_info["paths"])) for sample in json.load(open(path))]
    shard_dir = OUTPUT_DIR / f"_shards_{name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_size = -(-len(samples) // nb_shards)  # ceil
    shards = []
    for k in range(nb_shards):
        shard_path = shard_dir / f"shard{k}.json"
        json.dump(samples[k * shard_size:(k + 1) * shard_size], open(shard_path, "w"), ensure_ascii=False)
        shards.append((f"{name}__shard{k}", {**dataset_info, "paths": [str(shard_path)]}))
    print(f"{name}: {len(samples)} samples split in {nb_shards} shards of {shard_size}", flush=True)
    return shards


def merge_shards(name: str, nb_shards: int) -> None:
    """ Concatenate the shard parquets in order into <name>.parquet, then remove the shards """
    import pyarrow.parquet as pq

    shard_paths = [OUTPUT_DIR / f"{name}__shard{k}.parquet" for k in range(nb_shards)]
    schema = pq.read_schema(shard_paths[0])
    nb_rows = 0
    with pq.ParquetWriter(OUTPUT_DIR / f"{name}.parquet", schema) as writer:
        for shard_path in shard_paths:
            table = pq.read_table(shard_path)
            writer.write_table(table.cast(schema))
            nb_rows += table.num_rows
    for shard_path in shard_paths:
        shard_path.unlink()
    shutil.rmtree(OUTPUT_DIR / f"_shards_{name}")
    print(f"[MERGED] {name} ({nb_rows} rows)", flush=True)


def main() -> None:
    from panta_gen.read_config import read_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_data.yaml", help="Dataset config, relative to this folder")
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of dataset names to build")
    parser.add_argument("--task", default=None, help="Only build the datasets of this task (e.g. picto2text)")
    parser.add_argument("--picto-input-mode", default="latent", choices=["latent", "id"],
                        help="Input pictos as images ([IMG] tokens) or as picto id placeholders (picto id embedding)")
    parser.add_argument("--split-largest", type=int, default=1,
                        help="Build the largest dataset (json size) as N shards in parallel, merged at the end")
    args = parser.parse_args()

    config = read_config(str(current_path / args.config))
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

    jobs = [(name, datasets[name]) for name in names]
    largest = None
    if args.split_largest > 1:
        largest = max(names, key=lambda n: sum(os.path.getsize(p) for p in set(datasets[n]["paths"])))
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        jobs = [job for job in jobs if job[0] != largest] + split_dataset(largest, datasets[largest], args.split_largest)

    print(f"{len(jobs)} jobs, {min(MAX_WORKERS, len(jobs))} workers, picto input mode {args.picto_input_mode}, output in {OUTPUT_DIR}", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=get_context("spawn")) as pool:
        futures = {
            pool.submit(build_one, name, info, config["model"], True, args.picto_input_mode): name for name, info in jobs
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
    if largest is not None:
        merge_shards(largest, args.split_largest)


if __name__ == "__main__":
    main()
