from pathlib import Path
from typing import Any

import torch
import pytest

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from time import time


def dataloader_standard():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "test_processed.json"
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
                task=AvailableTasks.TEXT2SPEECH,
            ).split_dataset(nb_samples_val=8, shuffle=False)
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
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=2,
    )
    return dataloader


def dataloader_tar():
    """Fixture to load the Picto_To_Text_Dataset."""
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_to_speech_tar.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")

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
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader



@pytest.mark.parametrize(
        "dataloader",
    [
        dataloader_standard,
        dataloader_tar
    ],
)
def test_collate_text_to_speech_structure(dataloader):
    dataloader = dataloader()
    for batch in dataloader:
        # required keys
        for key in [
            "input_ids",
            "attention_mask",
            "input_ids_speech",
            "attention_mask_audio",
            "labels",
            "labels_speech",
            "task",
        ]:
            assert key in batch
        for key, value in batch.items():
            print(f"======== {key} =========")
            print(value)
        # shape consistency
        assert batch["input_ids"].shape == batch["attention_mask"].shape
        assert (
            batch["input_ids_speech"].shape
            == batch["attention_mask_audio"].shape
        )

        # batch dimension consistency
        assert batch["input_ids"].shape[0] == batch["input_ids_speech"].shape[0]
    

def test_sequence_lengths_are_bounded():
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

    dataset_single = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )

    batch_size = 2
    dataset_single.dataset = dataset_single.dataset[:batch_size]
    dataset_single.dataset[0]["text"] *= 1000  # force overflow

    dataset = UnifiedPantaDataset(datasets=[dataset_single])

    sampler = GlobalTaskDistributedSampler(
        datasets=dataset,
        batch_size=batch_size,
        rank=0,
        world_size=1,
        shuffle=False,
    )

    processor = PantaProcessor(
        model_max_length=20,
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=GroupedPantaCollate(processor),
    )

    for batch in dataloader:
        assert batch["input_ids"].shape[1] <= processor.model_max_length
        assert batch["input_ids_speech"].shape[1] <= processor.model_max_length
        assert batch["attention_mask_audio"].sum() > 0



@pytest.mark.parametrize(
        "dataloader",
    [
        dataloader_standard,
        dataloader_tar
    ],
)
def test_text_labels_masking(dataloader):
    dataloader = dataloader()
    for batch in dataloader:
        labels = batch["labels"]
        input_ids = batch["input_ids"]

        # PAD tokens must be ignored
        pad_positions = input_ids == input_ids.min()
        assert torch.all(labels[pad_positions] == -100)

        # BOS token must be ignored if present
        # bos_positions = labels == labels.max()
        # assert torch.all(labels[bos_positions] == -100)



@pytest.mark.parametrize(
        "dataloader",
    [
        dataloader_standard,
        dataloader_tar
    ],
)


def test_only_acoustic_tokens_are_learned(dataloader):
    dataloader = dataloader()
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    processor = PantaProcessor(
        model_max_length=2000,
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
    )
    thresh = processor.audio_tokenizer.min_index_to_predict
    for batch in dataloader:
        input_ids_speech = batch["input_ids_speech"]
        labels_speech = batch["labels_speech"]

        # all non-masked labels must correspond to acoustic tokens
        valid = (labels_speech != -100) & (labels_speech != 7)

        assert torch.all(input_ids_speech[valid] >= thresh)

        # ensure some acoustic tokens are learned
        assert valid.any()



if __name__ == "__main__":
    #dataloader = test_collate_text_to_speech()
    test_collate_text_to_speech_structure(dataloader=dataloader_standard)