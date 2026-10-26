from pathlib import Path
import tempfile

import torch
from panta_gen.model.model import PantaMultiModal, build_config
from panta_gen.read_config import read_config
from safetensors import safe_open
from transformers import Mistral3ForConditionalGeneration





def test_init_model_from_pretrained(model_instruct):
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config_instruct"
        / "config.yaml"
    )
    model_instruct.init_from_pretrained(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
    )

def test_compare_initiale_backbone_model(model_instruct):
    inputs_ids = torch.arange(10).reshape(1, -1) + 10_000
    attention_mask = torch.ones_like(inputs_ids)

    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config_instruct"
        / "config.yaml"
    )
    model_instruct.init_from_pretrained(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
    )
    model_instruct.eval()

    with torch.no_grad():
        outputs = model_instruct.text_model(
            input_ids=inputs_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

    model_reference = Mistral3ForConditionalGeneration.from_pretrained(
        config["model"]["text_model"]["name"],
    )

    model_reference.eval()
    model_reference.to(dtype=torch.float32)
    model_instruct.to(dtype=torch.float32)
    # build a sentence
    with torch.no_grad():
        outputs_reference = model_reference(
            input_ids=inputs_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
    assert torch.allclose(outputs.hidden_states[0][:, :3, :3].flatten().to(dtype=torch.float32), outputs_reference.hidden_states[0][:, :3, :3].flatten().to(dtype=torch.float32), atol=1e-6), "The initial hidden states are not the same as the reference model"



def test_save_load_model(model_instruct):
    """ The training checkpoints are saved / reloaded in fp32 without any loss, and the decoders lm_head stay tied """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        path = str(tmp_path / "model")
        model_instruct.save_model_safetensors(name_to_save=path)
        # Every saved floating point tensor is in fp32 and identical to the weights of the model
        state_dict = model_instruct.state_dict()
        with safe_open(f"{path}.safetensors", framework="pt") as file:
            for key in file.keys():
                tensor = file.get_tensor(key)
                if tensor.is_floating_point():
                    assert tensor.dtype == torch.float32, f"{key} is saved in {tensor.dtype}"
                    assert torch.equal(tensor, state_dict[key].to(torch.float32)), f"{key} is different after the save"
                else:
                    assert torch.equal(tensor, state_dict[key]), f"{key} is different after the save"
        del state_dict
        # Perturb a weight: the reload must restore it exactly
        embed_picto = model_instruct.decoder_picto.model.embed_tokens.weight
        reference = embed_picto.detach().clone()
        with torch.no_grad():
            embed_picto.add_(1.0)
        missing, unexpected = model_instruct.load_model_safetensors(name_to_load=path)
        assert not unexpected, f"Unexpected keys: {unexpected}"
        assert all(key.endswith("lm_head.weight") for key in missing), f"Missing keys: {missing}"
        assert model_instruct.decoder_picto.model.embed_tokens.weight.dtype == torch.float32
        assert torch.equal(model_instruct.decoder_picto.model.embed_tokens.weight, reference)
    assert model_instruct.decoder_audio.lm_head.weight is model_instruct.decoder_audio.model.embed_tokens.weight
    assert model_instruct.decoder_picto.lm_head.weight is model_instruct.decoder_picto.model.embed_tokens.weight


def test_should_be_the_same(model_instruct):
    assert model_instruct.text_model.lm_head.weight is model_instruct.text_model.language_model.embed_tokens.weight
    assert model_instruct.decoder_audio.lm_head.weight is model_instruct.decoder_audio.model.embed_tokens.weight
    assert model_instruct.decoder_picto.lm_head.weight is model_instruct.decoder_picto.model.embed_tokens.weight

#####
def last_two_layers_should_be_the_same(model_instruct):
    for i in range(1, 4):
        assert torch.all(model_instruct.decoder_audio.model.layers[-i].self_attn.k_proj.weight == model.text_model.language_model.layers[-i].self_attn.k_proj.weight)
        assert torch.all(model_instruct.decoder_picto.model.layers[-i].self_attn.k_proj.weight == model.text_model.language_model.layers[-i].self_attn.k_proj.weight)


if __name__ == "__main__":
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/pre_trained_weights/instruct"
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    test_compare_initiale_backbone_model(model)