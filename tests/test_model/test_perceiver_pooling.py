""" Picto input encoders: perceiver pooling (latent mode) and picto id embedding (id mode). Tiny config, no pretrained weights needed """
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Mistral3Config, Ministral3Config, PixtralVisionConfig

from panta_gen.model.panta_encoder import PICTO_ID_TOKEN_INDEX, PantaTextGenerator, PerceiverPooling

HIDDEN = 256
NB_TOKENS_PER_PICTO = 4
VOCAB_PICTO = 50


def _tiny_config() -> Mistral3Config:
    text = Ministral3Config(hidden_size=HIDDEN, intermediate_size=512, num_hidden_layers=1, num_attention_heads=8,
                            num_key_value_heads=2, head_dim=32, vocab_size=1000)
    vision = PixtralVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
                                 image_size=224, patch_size=14)
    config = Mistral3Config(text_config=text, vision_config=vision)
    config.nb_tokens_per_picto = NB_TOKENS_PER_PICTO
    config.config_picto_decoder = Ministral3Config(vocab_size=VOCAB_PICTO)
    return config


def _assert_gentle_init(pooling: PerceiverPooling) -> None:
    assert torch.equal(pooling.v_proj.weight, torch.eye(HIDDEN))
    assert torch.equal(pooling.o_proj.weight, torch.eye(HIDDEN))
    assert bool((pooling.mlp[2].weight == 0).all())


def test_pooling_is_perceiver_with_gentle_init():
    model = PantaTextGenerator(_tiny_config())
    assert isinstance(model.pooling_image, PerceiverPooling)
    _assert_gentle_init(model.pooling_image)


def test_perceiver_output_at_init_is_convex_combination():
    pooling = PantaTextGenerator(_tiny_config()).pooling_image
    x = torch.randn(3, 64, HIDDEN)
    out = pooling(x)
    assert out.shape == (3 * NB_TOKENS_PER_PICTO, HIDDEN)
    out = out.view(3, NB_TOKENS_PER_PICTO, HIDDEN)
    # Each latent is a softmax-weighted mean of the image tokens: inside their per-dimension range
    assert (out <= x.max(dim=1, keepdim=True).values + 1e-5).all()
    assert (out >= x.min(dim=1, keepdim=True).values - 1e-5).all()


def test_reload_keeps_trained_perceiver_weights():
    model = PantaTextGenerator(_tiny_config())
    with torch.no_grad():
        model.pooling_image.v_proj.weight.add_(1.0)
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        reloaded = PantaTextGenerator.from_pretrained(folder)
    assert torch.equal(reloaded.pooling_image.v_proj.weight, model.pooling_image.v_proj.weight)


def test_checkpoint_without_perceiver_gets_gentle_init():
    """ Checkpoints saved before the perceiver (e.g. pre_trained_weights/instruct) have no pooling weights """
    model = PantaTextGenerator(_tiny_config())
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        path = Path(folder) / "model.safetensors"
        state_dict = {k: v for k, v in load_file(path).items() if not k.startswith("pooling_image.")}
        state_dict["pooling_image.attn.weight"] = torch.randn(NB_TOKENS_PER_PICTO, HIDDEN)  # old pooling, now unexpected
        save_file(state_dict, path, metadata={"format": "pt"})
        reloaded = PantaTextGenerator.from_pretrained(folder)
    _assert_gentle_init(reloaded.pooling_image)


def test_picto_ids_replace_placeholder_embeddings():
    model = PantaTextGenerator(_tiny_config()).eval()
    input_ids = torch.tensor([[1, 5, PICTO_ID_TOKEN_INDEX, PICTO_ID_TOKEN_INDEX, 6], [1, PICTO_ID_TOKEN_INDEX, 7, 8, 9]])
    picto_ids = torch.tensor([10, 11, 12])
    captured = {}
    hook = model.language_model.register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(embeds=kwargs["inputs_embeds"]), with_kwargs=True
    )
    model(input_ids=input_ids, picto_ids_input=picto_ids)
    hook.remove()
    embeds, table, text = captured["embeds"], model.picto_id_embedding.weight, model.language_model.embed_tokens.weight
    # Placeholders get the picto id embeddings in order (batch then position), other tokens are unchanged
    assert torch.equal(embeds[0, 2], table[10]) and torch.equal(embeds[0, 3], table[11]) and torch.equal(embeds[1, 1], table[12])
    assert torch.equal(embeds[0, 1], text[5]) and torch.equal(embeds[1, 2], text[7])


def test_picto_ids_count_mismatch_raises():
    model = PantaTextGenerator(_tiny_config())
    input_ids = torch.tensor([[1, PICTO_ID_TOKEN_INDEX, PICTO_ID_TOKEN_INDEX]])
    with pytest.raises(ValueError):
        model(input_ids=input_ids, picto_ids_input=torch.tensor([3]))


def test_expand_picto_ids_for_beam_search():
    model = PantaTextGenerator(_tiny_config())
    input_ids = torch.tensor([[1, PICTO_ID_TOKEN_INDEX, PICTO_ID_TOKEN_INDEX], [1, PICTO_ID_TOKEN_INDEX, 4]])
    _, kwargs = model._expand_inputs_for_generation(expand_size=2, input_ids=input_ids, picto_ids_input=torch.tensor([10, 11, 12]))
    assert kwargs["picto_ids_input"].tolist() == [10, 11, 10, 11, 12, 12]
