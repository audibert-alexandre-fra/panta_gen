from pathlib import Path

import torch
import pytest

from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.data_processing.prompt_instruct import SYSTEM_PROMPT

# Imposed by apply_chat_template at the beginning of every conversation
SYSTEM_TEMPLATE = "[SYSTEM_PROMPT]" + SYSTEM_PROMPT + "[/SYSTEM_PROMPT]"


def dataloader_standard():
    """Fixture to load the Picto_To_Text_Dataset."""
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config_instruct" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=100
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader

def dataloader_tar():
    """Fixture to load the Picto_To_Text_Dataset."""
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_to_speech_tar.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=100
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader


@pytest.mark.parametrize(
        "dataloader",
    [
        dataloader_standard,
        dataloader_tar
    ],
)

def test_collate_speech_to_text_simple(dataloader):
    dataloader = dataloader()
    for batch in dataloader:
        assert list(batch.keys()) == ['input_ids', 'attention_mask', 'labels', 'task', 'input_features', 'attention_mask_audio_encoder']


@pytest.mark.parametrize(
        "dataloader",
    [
        dataloader_standard,
        dataloader_tar
    ],
)
def test_collate_text_is_the_same(dataloader):
    dataloader = dataloader()
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT)
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    for batch in dataloader:
        for text, data in zip(processor.decode(batch["input_ids"]), dataset_single.dataset):
            text = text.split('[/INST]')[1]
            process = text.replace(processor.tokenizer.pad_token, "")
            process = process.replace("[IMG]", "")
            ground_true = data['text_output'] + processor.tokenizer.eos_token
            assert process == ground_true, f"The text is not the same {process} != {ground_true}"
            break
        break


def test_length():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT)
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    batch_size = 2
    dataset_single.dataset = dataset_single.dataset[:batch_size]
    dataset_single.dataset[0]["text_output"] *= 1000
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    dataset_single
                                ]
                            )
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        assert batch["input_ids"].shape[1] <= 2048


@pytest.mark.parametrize(
        "dataloader",
    [
        dataloader_standard,
        dataloader_tar
    ],
)

def test_manual(dataloader):
    dataloader = dataloader()
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    ground_trues =['<pad><pad><s>' + SYSTEM_TEMPLATE + '[INST]Transcris cet enregistrement : [AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][/INST]Les données sont importantes.</s>', '<s>' + SYSTEM_TEMPLATE + '[INST]Transcris cet enregistrement : [AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][/INST]Bonjour, comment allez-vous?</s>']
    for batch in dataloader:
        outputs = list(processor.decode(batch["input_ids"]))
        print(outputs)
        assert outputs == ground_trues
        break


if __name__ == "__main__":
    test_manual(dataloader_standard)
