""" Pretokenize all inputs_outputs """

import os
from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks, dict_task_name_available_task
from panta_gen.data_processing.collate_tokenize import CollateForPreTokenize, CollatePreTokenizeFunction, CollateTrainingTokenize
from panta_gen.data_processing.collate_tokenize_instruct import CollatePreTokenizeInstruct
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import argparse


def pre_tokenize(task: AvailableTasks, dataset_name: str, jsons_path: list[str], processor: PantaProcessor, device, instruct: bool=False) -> None:
    """ Pre tokenize a datasets

    Args:
        task (AvailableTasks): The type of task that we want to treat
        dataset_name (str): The name of the dataset. It will be the name of dataset used for the sauvegarde
        jsons_path (list[str]): list of jsons path
        processor (PantaProcessor): The processor that we want to use

    Raises:
        ValueError: _description_
    """
    if task not in AvailableTasks:
        raise ValueError("The task is not available")

    # Build our Panta dataset, we will use the same function than before to process the data
    dataset = PantaDataset(
                name=dataset_name,
                jsons_path = jsons_path,
                task=task,
                importance=1,
            )
    # Build our Unified Panta dataset
    dataset_panta = UnifiedPantaDataset(datasets=[dataset])

    # Build our processor
    if instruct:
        collate_fn = CollatePreTokenizeInstruct(processor=processor)
    else:
        collate_fn = CollateForPreTokenize(processor=processor)

    # Build our sampler, we can use the same sampler than before
    sampler = GlobalTaskDistributedSampler(
        datasets=dataset_panta,
        batch_size=1, # Batch de 1, not optimized but we are sure that we have not useless padding
        rank=0, # rank should be 0  code for single gpu
        world_size=1, # code for single gpu
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here, be cause we don't want to upsample at this time
    )
    dataloader = torch.utils.data.DataLoader(
        dataset_panta,
        batch_size=1,
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=2 if device == "cpu" else 0,
        sampler=sampler
    )
    records_chunk = []
    for i, batch in tqdm(enumerate(dataloader)):
        # Compute task in parquet format
        print(batch)
        task = batch.pop('task') # remove the task
        assert task is not None, "Task should not be None"
        record = {key: value.squeeze().tolist() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        record.update({"task": task.value.name})
        records_chunk.append(record)
    # Save in parquet
    if len(records_chunk) > 0:
        table = pa.Table.from_pylist(records_chunk)
        pq.write_table(table, f"{dataset_name}.parquet")


def process_all_dataset(config: dict, instruct: bool=False) -> None:
    """
    Process all datasets in a config file
    """
    # check that dataset name are different
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]
    )
    names_dataset = list(config["datasets"]['datasets'].keys())
    if len(names_dataset) != len(set(names_dataset)):
        raise ValueError("Dataset names must be unique")
    for dataset_name in config["datasets"]['datasets']:
        dataset_info = config["datasets"]['datasets'][dataset_name]
        task = dict_task_name_available_task[dataset_info["task"]]
        # Pre-tokenize
        pre_tokenize(task=task,
                     dataset_name=dataset_name,
                     jsons_path=list(set(dataset_info["paths"])),
                     processor=processor,
                     device=device,
                     instruct=instruct
        ) # list set to remvoe duplicates




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_pre_tokenize.yaml")
    args = parser.parse_args()

    current_path = Path(__file__).resolve().parent.parent
    config = read_config(current_path / 'config' / args.config)
    process_all_dataset(config)





