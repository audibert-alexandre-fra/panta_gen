import os
from pathlib import Path

from jiwer import process
from nltk import data
import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_tokenize import CollateTrainingTokenize
from panta_gen.data_processing.dataset import PantaDataset, ParquetPantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.pre_tokenize.pre_tokenize import pre_tokenize
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from torch.utils.data import DataLoader
import pytest

def test_build_dataset_pretokenzie():
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "test.parquet"
    dataset = ParquetPantaDataset(parquet_path=[path_to_paquet],  task=AvailableTasks.TEXT2PICTO)
    assert isinstance(len(dataset), int)
    assert len(dataset) == 10
    print(dataset[0])


@pytest.mark.parametrize(
    "task",
    [
        AvailableTasks.PICTO2TEXT,
        AvailableTasks.SPEECH2TEXT,
        AvailableTasks.TEXT2SPEECH,
        AvailableTasks.TEXT2PICTO,
    ],
)
def test_build_compare_pre_tokenize(task: AvailableTasks):
    batch_size = 4
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path / "config_test_tokenized.yaml")
    json_path = "/home/getalp/audibeal/panta_genaratif/panta_gen/datasets/train_test_short.json"
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    dataset_name = "test"
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")
    
    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=[json_path],
        processor=processor,
        device="cpu"
    )
    # Build Dataset to Compare
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])


    dataset_standard = PantaDataset(jsons_path=[json_path], task=task)
    unified_dataset_standard = UnifiedPantaDataset(datasets=[dataset_standard])

    # Build Collate
    collate_fn_parquet = CollateTrainingTokenize(processor=processor, sampling_speaker_token=0)
    collate_fn_standard = GroupedPantaCollate(processor=processor)

    # Build Sampler
    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    sampler_standard = GlobalTaskDistributedSampler(
        datasets=unified_dataset_standard,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )

    # Build Dataloader
    dataloader_parquet = torch.utils.data.DataLoader(
        unified_dataset_parquet,
        sampler=sampler_parquet,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet,
        num_workers=0)
    
    dataloader_standard = torch.utils.data.DataLoader(
        unified_dataset_standard,
        sampler=sampler_standard,
        batch_size=batch_size,
        collate_fn=collate_fn_standard,
        num_workers=0)

    for i, (data_parquet, data_standard) in enumerate(zip(dataloader_parquet, dataloader_standard)):
        for key in data_standard.keys():
            if isinstance(data_parquet[key], torch.Tensor):
                assert torch.all(data_parquet[key] == data_standard[key])
            else:
                assert data_parquet[key] == data_standard[key]
        break
    os.remove(dataset_name + ".parquet")


@pytest.mark.parametrize(
    "task",
    [
        AvailableTasks.SPEECH2TEXT,
        AvailableTasks.TEXT2SPEECH,
    ],
)
def test_build_compare_pre_tokenize_tar(task: AvailableTasks):
    batch_size = 4
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path / "config_test_tokenized.yaml")
    json_path = "/home/getalp/audibeal/panta_genaratif/panta_gen/data_exemples/text_to_speech_tar.json"
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    dataset_name = "test"
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")
    
    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=[json_path],
        processor=processor,
        device="cpu"
    )
    # Build Dataset to Compare
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])


    dataset_standard = PantaDataset(jsons_path=[json_path], task=task)
    unified_dataset_standard = UnifiedPantaDataset(datasets=[dataset_standard])

    # Build Collate
    collate_fn_parquet = CollateTrainingTokenize(processor=processor, sampling_speaker_token=0)
    collate_fn_standard = GroupedPantaCollate(processor=processor)

    # Build Sampler
    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    sampler_standard = GlobalTaskDistributedSampler(
        datasets=unified_dataset_standard,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )

    # Build Dataloader
    dataloader_parquet = torch.utils.data.DataLoader(
        unified_dataset_parquet,
        sampler=sampler_parquet,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet,
        num_workers=0)
    
    dataloader_standard = torch.utils.data.DataLoader(
        unified_dataset_standard,
        sampler=sampler_standard,
        batch_size=batch_size,
        collate_fn=collate_fn_standard,
        num_workers=0)

    for i, (data_parquet, data_standard) in enumerate(zip(dataloader_parquet, dataloader_standard)):
        for key in data_standard.keys():
            if isinstance(data_parquet[key], torch.Tensor):
                assert torch.all(data_parquet[key] == data_standard[key])
            else:
                assert data_parquet[key] == data_standard[key]
    os.remove(dataset_name + ".parquet")


def test_build_tar_no_tar():
    task = AvailableTasks.SPEECH2TEXT
    batch_size = 4
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path / "config_test_tokenized.yaml")
    json_path = "/home/getalp/audibeal/panta_genaratif/panta_gen/data_exemples/text_to_speech_tar.json"
    json_path_2 = "/home/getalp/audibeal/panta_genaratif/panta_gen/datasets/train_test_short.json"
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    dataset_name = "/home/getalp/audibeal/panta_genaratif/panta_gen/datasets/train_test_short.json"
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")
    
    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=[json_path, json_path_2],
        processor=processor,
        device="cpu"
    )
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])

    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    collate_fn_parquet = CollateTrainingTokenize(processor=processor, sampling_speaker_token=0)
    dataloader_parquet = torch.utils.data.DataLoader(
        unified_dataset_parquet,
        sampler=sampler_parquet,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet,
        num_workers=0)
    for i, batch in enumerate(dataloader_parquet):
        print(batch)




if __name__ == '__main__':
    test_build_compare_pre_tokenize_tar(AvailableTasks.TEXT2SPEECH)