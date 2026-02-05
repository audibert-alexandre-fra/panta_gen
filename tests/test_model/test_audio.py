
from pathlib import Path
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import pytest

from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.read_config import read_config
from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import MimiPantaAudioTokenizer
from panta_gen.processor.base_processor import PantaProcessor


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
        audio_tokenizer = MimiPantaAudioTokenizer(device="cpu"),
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"],
        compress_audio_ration=100
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader

def test_compare_initiale_backbone_audio(dataloader):
    name_model = "openai/whisper-large-v3"
    audio_projector_ref = AutoModelForSpeechSeq2Seq.from_pretrained(name_model)
    audio_projector_ref = audio_projector_ref.model.encoder
    audio_projector_ref.eval()

    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    config_model = build_config(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=name_model
    )

    model = PantaMultiModal(config_model)
    model.init_from_pretrained(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=name_model
    )
    model.to(dtype=torch.float32)
    model.eval()
    audio_projector = model.text_model.audio_encoder
    audio_projector.eval()

    for batch in dataloader:
        output_ref = audio_projector(batch["input_features"], attention_mask=batch["attention_mask_audio_encoder"])
        output = audio_projector_ref(batch["input_features"], attention_mask=batch["attention_mask_audio_encoder"])
        assert torch.allclose(output.last_hidden_state[:, :3, :3].flatten(), output_ref.last_hidden_state[:, :3, :3].flatten(), atol=1e-5)


if __name__ == "__main__":
    test_compare_initiale_backbone_audio(dataloader=dataloader())