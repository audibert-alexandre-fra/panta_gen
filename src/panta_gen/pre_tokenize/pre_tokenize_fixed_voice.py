""" Pretokenize all inputs_outputs """

import os
from pathlib import Path

from mistral_common import tokens
import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks, dict_task_name_available_task
from panta_gen.data_processing.collate import TextToSpeechInstructCollateStaticSpeaker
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


def pre_tokenize_fixed_voice(
        task,
        dataset_name,
        jsons_path,
        processor,
        device,
        instruct=False,
        fixed_voice_token: None | torch.Tensor=None
    ) -> None:
    if task != AvailableTasks.TEXT2SPEECH:
        raise ValueError(" The task should be text2speech for pre-tokenization with fixed voice")
    if fixed_voice_token is None:
        raise ValueError(" The fixed voice should note be None")
    fixed_voice_token = fixed_voice_token.to(device).flatten()
    if len(fixed_voice_token) != processor.nb_token_speaker_tokens - 2:
        raise ValueError(f" The number of fixed voice tokens should be equal to {processor.nb_token_speaker_tokens} and the current number is {len(fixed_voice_token)}")
    # Build our current dataset
    dataset = PantaDataset(
        name=dataset_name,
        jsons_path=jsons_path,
        task=task,
        importance=1,
    )

    dataset_panta = UnifiedPantaDataset(datasets=[dataset])
    if instruct:
        collate_fn = TextToSpeechInstructCollateStaticSpeaker(tokens=fixed_voice_token, processor=processor)
    else:
        raise NotImplementedError("Only for instruct currently")

    sampler = GlobalTaskDistributedSampler(
        datasets=dataset_panta,
        batch_size=1,
        rank=0,
        world_size=1,
        shuffle=False,
        apply_upsampling=False
    )
    dataloader = torch.utils.data.DataLoader(
        dataset_panta,
        batch_size=1,
        collate_fn=collate_fn,
        num_workers=4 if device == "cpu" else 0, # To avoid cuda error due to workers
        sampler=sampler
    )

    CHUNK_SIZE = 1000 
    records_chunk = []
    writer = None
    output_path = f"{dataset_name}.parquet"

    for i, batch in tqdm(enumerate(dataloader)):
        task_val = batch.pop('task')
        assert task_val is not None, "Task should not be None"

        record = {
            key: value.squeeze().tolist() if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        record["task"] = task_val.value.name
        records_chunk.append(record)

        # Flush par chunk
        if len(records_chunk) >= CHUNK_SIZE:
            table = pa.Table.from_pylist(records_chunk)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)
            records_chunk = [] 

    # Flush du reste
    if records_chunk:
        table = pa.Table.from_pylist(records_chunk)
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)

    if writer is not None:
        writer.close()


def process_all_dataset_fixed_voice(config: dict, instruct: bool=False, speaker_tokens: torch.Tensor=None) -> None:
    """
    Process all datasets in a config file
    """
    # check that dataset name are different
    if not(instruct):
        raise ValueError(" For fixed voice pre-tokenized only instruct is supported")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    speaker_tokens = speaker_tokens.to(device)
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
        pre_tokenize_fixed_voice(task=task,
                     dataset_name=dataset_name,
                     jsons_path=list(set(dataset_info["paths"])),
                     processor=processor,
                     device=device,
                     instruct=instruct,
                     fixed_voice_token=speaker_tokens
        ) # list set to remvoe duplicates




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_pre_tokenize.yaml")
    args = parser.parse_args()

    current_path = Path(__file__).resolve().parent.parent
    config = read_config(current_path / 'config' / args.config)
    process_all_dataset_fixed_voice(config)





