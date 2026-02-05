from pathlib import Path

import torch
from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.read_config import read_config
from transformers import AutoConfig, Ministral3Config, MistralConfig, PixtralVisionConfig, Mistral3ForConditionalGeneration


def test_build_config():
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


def test_init_model():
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
    model = PantaMultiModal(config)
    print(model)


def test_init_model_from_pretrained():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    config_model = build_config(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=config["processor"]["speech_model_str"]["model"],
    )
    model = PantaMultiModal(config_model)
    print(model)
    model.init_from_pretrained(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=config["processor"]["speech_model_str"]["model"],
    )

def test_compare_initiale_backbone_model():
    inputs_ids = torch.arange(10).reshape(1, -1) + 10_000
    attention_mask = torch.ones_like(inputs_ids)

    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    config_model = build_config(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=config["processor"]["speech_model_str"]["model"],
    )

    model = PantaMultiModal(config_model)
    model.init_from_pretrained(
        name_text_model=config["processor"]["text_model_name"]["model"],
        name_audio_model=config["processor"]["speech_model_str"]["model"],
    )
    model.eval()

    with torch.no_grad():
        outputs = model(
            input_ids=inputs_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

    model_reference = Mistral3ForConditionalGeneration.from_pretrained(
        config["processor"]["text_model_name"]["model"],
    )

    model_reference.eval()
    # build a sentence
    with torch.no_grad():
        outputs_reference = model_reference(
            input_ids=inputs_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
    assert torch.allclose(outputs.hidden_states[0][:, :3, :3].flatten(), outputs_reference.hidden_states[0][:, :3, :3].flatten(), atol=1e-6), "The initial hidden states are not the same as the reference model"



if __name__ == "__main__":
    test_compare_initiale_backbone_model()