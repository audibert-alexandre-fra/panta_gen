from pathlib import Path
import tempfile

import torch
from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.read_config import read_config
from transformers import Mistral3ForConditionalGeneration


def test_build_config():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    config = build_config(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
    )
    assert hasattr(config, "text_config")
    assert hasattr(config, "vision_config")
    assert hasattr(config, "audio_config")




def test_init_model_from_pretrained(model):
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    model.init_from_pretrained(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
    )

def test_compare_initiale_backbone_model(model):
    inputs_ids = torch.arange(10).reshape(1, -1) + 10_000
    attention_mask = torch.ones_like(inputs_ids)

    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    model.init_from_pretrained(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
    )
    model.eval()

    with torch.no_grad():
        outputs = model.text_model(
            input_ids=inputs_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

    model_reference = Mistral3ForConditionalGeneration.from_pretrained(
        config["model"]["text_model"]["name"],
    )

    model_reference.eval()
    model_reference.to(dtype=torch.float32)
    model.to(dtype=torch.float32)
    # build a sentence
    with torch.no_grad():
        outputs_reference = model_reference(
            input_ids=inputs_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
    assert torch.allclose(outputs.hidden_states[0][:, :3, :3].flatten().to(dtype=torch.float32), outputs_reference.hidden_states[0][:, :3, :3].flatten().to(dtype=torch.float32), atol=1e-6), "The initial hidden states are not the same as the reference model"



def test_save_load_model(model):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        path = str(tmp_path / "model")
        model.save_model_safetensors(name_to_save=path)
        model.load_model_safetensors(name_to_load=path)


def test_should_be_the_same(model):
    assert model.text_model.lm_head.weight is model.text_model.language_model.embed_tokens.weight
    assert model.decoder_audio.lm_head.weight is model.decoder_audio.model.embed_tokens.weight
    assert model.decoder_picto.lm_head.weight is model.decoder_picto.model.embed_tokens.weight


def test_last_two_layers_should_be_the_same(model):
    for i in range(1, 4):
        assert torch.all(model.decoder_audio.model.layers[-i].self_attn.k_proj.weight == model.text_model.language_model.layers[-i].self_attn.k_proj.weight)
        assert torch.all(model.decoder_picto.model.layers[-i].self_attn.k_proj.weight == model.text_model.language_model.layers[-i].self_attn.k_proj.weight)


def test_should_be_the_same(model_instruct):
    assert model_instruct.text_model.lm_head.weight is model_instruct.text_model.language_model.embed_tokens.weight
    assert model_instruct.decoder_audio.lm_head.weight is model_instruct.decoder_audio.model.embed_tokens.weight
    assert model_instruct.decoder_picto.lm_head.weight is model_instruct.decoder_picto.model.embed_tokens.weight


def test_last_two_layers_should_be_the_same(model_instruct):
    for i in range(1, 4):
        assert torch.all(model_instruct.decoder_audio.model.layers[-i].self_attn.k_proj.weight == model_instruct.text_model.language_model.layers[-i].self_attn.k_proj.weight)
        assert torch.all(model_instruct.decoder_picto.model.layers[-i].self_attn.k_proj.weight == model_instruct.text_model.language_model.layers[-i].self_attn.k_proj.weight)


def test_type(model):
    assert model.dtype == torch.bfloat16

def test_type(model_instruct):
    # The test model is the float32 checkpoint (conftest.py)
    assert model_instruct.dtype == torch.float32



if __name__ == "__main__":
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/model/test_panta_multimodal"
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    print(model)
    test_last_two_layers_should_be_the_same(model)