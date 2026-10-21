from pathlib import Path

import torch
from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import pytest


@pytest.fixture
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
        / "config_instruct"
        / "config.yaml"
    )

    dataset = UnifiedPantaDataset(
        datasets=[
            PantaDataset(
                jsons_path=[str(json_path)],
                task=AvailableTasks.TEXT2SPEECH,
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
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4, 
    )

    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn,
    )

    return dataloader


@pytest.fixture()
def dataloader_tar():
    """Fixture to load the Picto_To_Text_Dataset."""
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_to_speech_tar.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config_instruct" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2SPEECH),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader



def test_forward_text_to_speech(dataloader, model_instruct):
    model_instruct.to(dtype=torch.float32)
    for batch in dataloader:
        print(model_instruct(**batch))


def test_forward_text_to_speech_tar(dataloader, model_instruct):
    model_instruct.to(dtype=torch.float32)
    for batch in dataloader:
        print(model_instruct(**batch))


if __name__ == "__main__":
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/pre_trained_weights/instruct"
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    test_forward_text_to_speech(model_instruct=model, dataloader=dataloader())