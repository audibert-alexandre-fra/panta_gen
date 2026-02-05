from pathlib import Path

import torch
from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import pytest


#@pytest.fixture
def dataloader():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )

    dataset = UnifiedPantaDataset(
        datasets=[
            PantaDataset(
                jsons_path=[str(json_path)],
                task=AvailableTasks.SPEECH2TEXT,
            )
        ]
    )

    batch_size = 2
    sampler = GlobalTaskDistributedSampler(
        datasets=dataset,
        batch_size=batch_size,
        rank=0,
        world_size=1,
        shuffle=False,
    )

    processor = PantaProcessor(
        model_max_length=2000,
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"],
        compress_audio_ration=4, 
    )

    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn,
    )

    return dataloader


#@pytest.fixture
def config():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    config = build_config(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=config["processor"]["speech_model_str"]["model"],
    )
    assert hasattr(config, "text_config")
    assert hasattr(config, "vision_config")
    assert hasattr(config, "audio_config")
    return config



def test_forward_speech_to_text(dataloader, config):
    model = PantaMultiModal(config)
    model.to(dtype=torch.float32)
    for batch in dataloader:
        model(**batch)

if __name__ == "__main__":
    test_forward_speech_to_text(dataloader=dataloader(), config=config())