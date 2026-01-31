from pathlib import Path

import torch
import pytest

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

@pytest.fixture
def dataloader():
    """Fixture to load the Picto_To_Text_Dataset."""
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader

def test_collate_speech_to_text_simple(dataloader):
    for batch in dataloader:
        print(batch)


def test_collate_text_is_the_same(dataloader):
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT)
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    for batch in dataloader:
        for text, data in zip(processor.decode(batch["input_ids"]), dataset_single.dataset):
            process = text.replace(processor.tokenizer.pad_token, "")
            process = process.replace("[AUDIO]", "")
            ground_true = processor.tokenizer.bos_token + data['text'] + processor.tokenizer.eos_token
            assert process == ground_true, f"The text is not the same {process} != {ground_true}"
            break
        break


def test_length():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT)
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
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        assert batch["input_ids"].shape[0] <= 2048


def test_manual(dataloader):
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    ground_trues = ['<pad><pad><s>[AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO]Les données sont importantes.</s>', '<s>[AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO]Bonjour, comment allez-vous?</s>']
    for batch in dataloader:
        outputs = list(processor.decode(batch["input_ids"]))
        print(outputs)
        assert outputs == ground_trues


