""" Build the PantaMultiModal model from the pre-trained weights (llm, pixtral, whisper), save it in float32 and check the reload """
import logging
from pathlib import Path

import torch
from panta_gen.model.model import PantaMultiModal, PantaMultiModalConfig, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

DTYPE = torch.float32


def check_dtype(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """ Check that every floating point parameter and buffer of the model is in dtype """
    wrong = [
        (name, tensor.dtype)
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if tensor.is_floating_point() and tensor.dtype != dtype
    ]
    assert not wrong, f"{len(wrong)} tensors are not in {dtype}, e.g. {wrong[:10]}"


def check_same_weights(state_dict_saved: dict[str, torch.Tensor], model: torch.nn.Module) -> None:
    """ Check that the reloaded weights are exactly the saved ones """
    state_dict_reloaded = model.state_dict()
    assert state_dict_saved.keys() == state_dict_reloaded.keys(), \
        f"Different keys: {set(state_dict_saved.keys()) ^ set(state_dict_reloaded.keys())}"
    different = [name for name, tensor in state_dict_saved.items() if not torch.equal(tensor, state_dict_reloaded[name])]
    assert not different, f"{len(different)} tensors are different after reload, e.g. {different[:10]}"


def check_tied_weights(model: PantaMultiModal) -> None:
    """ Check that the lm_head of the decoders are still tied with their embeddings """
    assert model.decoder_audio.lm_head.weight is model.decoder_audio.model.embed_tokens.weight
    assert model.decoder_picto.lm_head.weight is model.decoder_picto.model.embed_tokens.weight


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    current_path = Path(__file__).resolve().parent.parent
    config = read_config(current_path / "config_instruct" / "config_build_model_instruct.yaml")
    save_path = current_path / "pre_trained_weights" / "instruct_fp32"
    assert not save_path.exists(), f"{save_path} already exists, remove it or change save_path"

    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    config_model = build_config_model(config=config, processor=processor)
    logging.info("Build")
    model = PantaMultiModal(config_model)
    model.to(dtype=DTYPE)
    model.init_from_pretrained(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"]
    )
    # load_state_dict keeps the dtype of the model parameters, but check it anyway
    check_dtype(model, DTYPE)
    check_tied_weights(model)

    logging.info(f"Save in {save_path}")
    model.config.dtype = DTYPE
    model.save_pretrained(save_path)
    state_dict_saved = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    del model

    logging.info("Reload")
    model = PantaMultiModal.from_pretrained(save_path, local_files_only=True, dtype=DTYPE)
    check_dtype(model, DTYPE)
    check_tied_weights(model)
    check_same_weights(state_dict_saved, model)
    config_reloaded = PantaMultiModalConfig.from_pretrained(save_path, local_files_only=True)
    assert config_reloaded.audio_config is not None, "audio_config should be saved"
    logging.info(f"Reload OK: all weights in {DTYPE}, identical to the saved ones, decoders lm_head tied")
