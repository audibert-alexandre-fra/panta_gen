""" Pretokenize all inputs_outputs """

import os
from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks, dict_task_name_available_task
from panta_gen.data_processing.collate_tokenize import CollateForPreTokenize, CollatePreTokenizeFunction, CollateTrainingTokenize
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

current_path = Path(__file__).resolve().parent.parent
config = read_config(current_path / 'config' / 'config_pre_tokenize.yaml')
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cuda"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)


def pre_tokenize(task: AvailableTasks, dataset_name: str, jsons_path):
    if task not in AvailableTasks:
        raise ValueError("The task is not available")

    dataset = PantaDataset(
                name=dataset_name,
                jsons_path = jsons_path,
                task=task,
                importance=1,
            )
    dataset_panta = UnifiedPantaDataset(datasets=[dataset])
    collate_fn = CollateForPreTokenize(processor)
    sampler = GlobalTaskDistributedSampler(
        datasets=dataset_panta,
        batch_size=1,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    dataloader = torch.utils.data.DataLoader(
        dataset_panta,
        batch_size=1,
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=0,
        sampler=sampler
    )
    records_chunk = []
    for i, batch in tqdm(enumerate(dataloader)):
        # Transformer le batch en dict compatible Parquet
        task = batch.pop('task')
        record = {key: value.squeeze(0).tolist() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        record.update({"task": task.value.name})
        records_chunk.append(record)


    # Écrire le dernier chunk
    if len(records_chunk) > 0:
        table = pa.Table.from_pylist(records_chunk)
        pq.write_table(table, f"{dataset_name}.parquet")


def process_all_dataset(config):
    for dataset_name in config["datasets"]['datasets']:
        dataset_info = config["datasets"]['datasets'][dataset_name]
        task = dict_task_name_available_task[dataset_info["task"]]
        pre_tokenize(task=task, dataset_name=dataset_name, jsons_path=dataset_info["paths"])


    

if __name__ == '__main__':
    process_all_dataset(config)





