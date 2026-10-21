from pathlib import Path

import pytest
import torch
from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


@pytest.fixture()
def dataloader():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "speech_to_text_picto_speech.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config_instruct" / "config.yaml")
    dataset = UnifiedPantaDataset(datasets=[
        PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXTPICTOSPEECH)
    ])
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=batch_size, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"],
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    return torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)


def test_forward_speech_to_text_picto_speech(dataloader, model_instruct):
    """ One forward in full_model: the three output losses (text, picto, speech) are computed and combined """
    for batch in dataloader:
        task = batch.pop("task")
        with torch.no_grad():
            output = model_instruct(**batch, training_type="full_model", task=task)
        assert output.text_loss is not None
        assert output.picto_loss is not None
        assert output.audio_loss is not None
        loss = output.compute_loss(task=task, training_type="full_model")
        expected = (output.text_loss + output.picto_loss + output.audio_loss) / 3
        assert torch.isfinite(loss)
        assert torch.allclose(loss, expected)
        break
