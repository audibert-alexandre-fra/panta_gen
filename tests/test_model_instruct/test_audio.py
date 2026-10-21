
from pathlib import Path
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import pytest

from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.read_config import read_config
from panta_gen.data_processing.base_collate import GroupedPantaCollate, GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer

@pytest.fixture
def dataloader():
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
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader


def test_compare_initiale_backbone_audio(dataloader, model_instruct):
    name_model = "openai/whisper-large-v3"
    audio_projector_ref = AutoModelForSpeechSeq2Seq.from_pretrained(name_model, local_files_only=True)
    audio_projector_ref = audio_projector_ref.model.encoder
    # The test model is in float32: the whisper weights (fp16) are exact, no rounding of the reference
    audio_projector_ref.to(dtype=torch.float32)
    audio_projector_ref.eval()
    model_instruct.to(dtype=torch.float32)
    model_instruct.eval()
    audio_projector = model_instruct.text_model.audio_encoder
    audio_projector.eval()
    for batch in dataloader:
        output_ref = audio_projector(batch["input_features"], attention_mask=batch["attention_mask_audio_encoder"])
        output = audio_projector_ref(batch["input_features"], attention_mask=batch["attention_mask_audio_encoder"])
        print(torch.max(torch.abs(output.last_hidden_state - output_ref.last_hidden_state)))
        print(output.last_hidden_state - output_ref.last_hidden_state)
    
        assert torch.allclose(output.last_hidden_state[:, :3, :3].flatten(), output_ref.last_hidden_state[:, :3, :3].flatten(), atol=1e-5)


if __name__ == "__main__":
    from safetensors import safe_open
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/model/instruct"
    # with safe_open(str(path_to_pre_trained_model), framework="pt", device="cpu") as f:
    #     # Voir tous les noms des tenseurs
    #     print(f.keys())
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    # Comparer les poids de l'encoder audio directement en mémoire
    from transformers import AutoModelForSpeechSeq2Seq

    ref = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-large-v3", local_files_only=True)
    ref_encoder = ref.model.encoder

    for name, param in model.text_model.audio_encoder.named_parameters():
        if name in dict(ref_encoder.named_parameters()):
            ref_param = dict(ref_encoder.named_parameters())[name].to(param.dtype)
            diff = torch.max(torch.abs(param - ref_param)).item()
            if diff > 1e-3:
                print(f"DIFF {name}: {diff}")

    # model.load_model_safetensors(str(path_to_pre_trained_model / "model"))
    test_compare_initiale_backbone_audio(dataloader=dataloader(), model_instruct=model)