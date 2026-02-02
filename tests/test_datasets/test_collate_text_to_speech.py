from pathlib import Path

import torch
import pytest

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import MimiPantaAudioTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

@pytest.fixture
def dataloader():
    """Fixture to load the Picto_To_Text_Dataset."""
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2SPEECH),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    tokenizer = MimiPantaAudioTokenizer(device="cpu")
    processor = PantaProcessor(
        model_max_length=20,
        audio_tokenizer=tokenizer,
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader

def test_collate_speech_to_text_simple(dataloader):
    for batch in dataloader:
        print(batch)


def test_length():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2SPEECH)
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    batch_size = 2
    dataset_single.dataset = dataset_single.dataset[:batch_size]
    dataset_single.dataset[0]["text"]*= 1000
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    dataset_single
                                ]
                            )
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        model_max_length=20,
        audio_tokenizer = MimiPantaAudioTokenizer(device="cpu"),
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        print(batch["input_ids"].shape, batch["input_ids_speech"].shape)
        assert batch["input_ids"].shape[1] <= processor.model_max_length
        assert batch["input_ids_speech"].shape[1] <= processor.model_max_length



if __name__ == '__main__':
    test_length()