""" Merge the 4 single-task checkpoints (text2speech, text2picto, picto2text, speech2text) into one PantaMultiModal model,
save it in float32 (save_pretrained) and check the reload (same checks as save_reload_model.py).

Each checkpoint only trained one part of the model (the llm is frozen in adapter_decoder / encoder_decoder):
    - text2speech -> decoder_audio
    - text2picto  -> decoder_picto
    - picto2text  -> vision_tower, multi_modal_projector, pooling_image
    - speech2text -> audio_encoder, audio_adapter
Every other weight (llm, lm_head) is shared: by default we check that it is identical in the 4 checkpoints.

The checkpoints are read tensor by tensor (safe_open), so only one model is kept in memory.

Usage (from src/panta_gen/model/): python merge_checkpoints.py [--text2speech NAME] [--text2picto NAME] ...
"""
import argparse
import logging
from pathlib import Path

import torch
from safetensors import safe_open
from panta_gen.model.model import PantaMultiModal, PantaMultiModalConfig
from panta_gen.model.save_reload_model import check_dtype, check_tied_weights

DTYPE = torch.float32
CURRENT_PATH = Path(__file__).resolve().parent.parent
CHECKPOINTS_PATH = CURRENT_PATH / "training" / "checkpoints_save"

# Best checkpoint (lowest validation score in *_best.json) of each grid search
DEFAULT_CHECKPOINTS = {
    "text2speech": "text_to_speech_ft_single_voice_lr_5e-5_wd_0.01_best",
    "text2picto": "text_to_picto_instruct_fp32_adapter_decoder_50k_lr_5e-5_beta2_0.999_wd_0.01_best",
    "picto2text": "picto_to_text_instruct_fp32_encoder_decoder_lr_1e-6_beta2_0.999_wd_0.01_best",
    "speech2text": "speech_to_text_instruct_fp32_encoder_decoder_lr_5e-6_beta2_0.999_wd_0.01_best",
}

# Prefixes of the weights taken from each checkpoint
PREFIXES_TASK = {
    "text2speech": ("decoder_audio.",),
    "text2picto": ("decoder_picto.",),
    "picto2text": ("text_model.vision_tower.", "text_model.multi_modal_projector.", "text_model.pooling_image."),
    "speech2text": ("text_model.audio_encoder.", "text_model.audio_adapter."),
}

# The tied weights are saved only once in the checkpoints (under one of the two names)
TIED_NAMES = {
    "decoder_audio.lm_head.weight": "decoder_audio.model.embed_tokens.weight",
    "decoder_audio.model.embed_tokens.weight": "decoder_audio.lm_head.weight",
    "decoder_picto.lm_head.weight": "decoder_picto.model.embed_tokens.weight",
    "decoder_picto.model.embed_tokens.weight": "decoder_picto.lm_head.weight",
}


def owner_task(name: str) -> str | None:
    """ Task whose checkpoint provides this weight, None for the shared weights (llm) """
    for task, prefixes in PREFIXES_TASK.items():
        if name.startswith(prefixes):
            return task
    return None


def get_tensor(file, name: str) -> torch.Tensor:
    """ Read a tensor of a checkpoint, under its name or the name of its tied weight """
    keys = file.keys()
    if name in keys:
        return file.get_tensor(name)
    if name in TIED_NAMES and TIED_NAMES[name] in keys:
        return file.get_tensor(TIED_NAMES[name])
    raise KeyError(f"{name} not in the checkpoint")


@torch.no_grad()
def merge(model: PantaMultiModal, files: dict, check_shared: bool) -> None:
    """ Copy in the model the weights of each part from its checkpoint. The shared weights are taken from the first
    checkpoint and, if check_shared, compared with the other ones """
    first_task = next(iter(files))
    state_dict = model.state_dict()
    different_shared = []
    nb_per_task = {task: 0 for task in files}
    nb_shared = 0
    for name, tensor in state_dict.items():
        task = owner_task(name)
        if task is not None:
            tensor.copy_(get_tensor(files[task], name))
            nb_per_task[task] += 1
            continue
        reference = get_tensor(files[first_task], name)
        tensor.copy_(reference)
        nb_shared += 1
        if check_shared:
            for other_task, file in files.items():
                if other_task != first_task and not torch.equal(reference, get_tensor(file, name)):
                    different_shared.append((name, other_task))
    logging.info(f"Weights taken from each checkpoint: {nb_per_task}, shared weights (from {first_task}): {nb_shared}")
    assert not different_shared, \
        f"{len(different_shared)} shared weights differ between the checkpoints (was the llm trained?), e.g. {different_shared[:10]}"
    model.tie_weights_hand()


@torch.no_grad()
def check_same_as_checkpoints(model: PantaMultiModal, files: dict) -> None:
    """ Check that every weight of the model is exactly the one of its source checkpoint """
    first_task = next(iter(files))
    different = []
    for name, tensor in model.state_dict().items():
        task = owner_task(name) or first_task
        if not torch.equal(tensor, get_tensor(files[task], name).to(tensor.dtype)):
            different.append((name, task))
    assert not different, f"{len(different)} tensors are different from their checkpoint, e.g. {different[:10]}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for task, default in DEFAULT_CHECKPOINTS.items():
        parser.add_argument(f"--{task}", type=str, default=default,
                            help=f"Checkpoint name in training/checkpoints_save (without .safetensors), default {default}")
    parser.add_argument("--base", type=str, default=str(CURRENT_PATH / "pre_trained_weights" / "instruct_fp32"),
                        help="Model saved with save_pretrained, gives the config/architecture (its weights are overwritten)")
    parser.add_argument("--save_path", type=str, default=str(CURRENT_PATH / "pre_trained_weights" / "instruct_merged_fp32"))
    parser.add_argument("--no_check_shared", action="store_true",
                        help="Do not check that the shared weights (llm) are identical in the 4 checkpoints")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    save_path = Path(args.save_path)
    assert not save_path.exists(), f"{save_path} already exists, remove it or change --save_path"
    checkpoints = {task: CHECKPOINTS_PATH / f"{getattr(args, task)}.safetensors" for task in DEFAULT_CHECKPOINTS}
    for task, path in checkpoints.items():
        assert path.exists(), f"Checkpoint {task} not found: {path}"
        logging.info(f"{task}: {path.name}")

    logging.info(f"Build from {args.base}")
    model = PantaMultiModal.from_pretrained(args.base, local_files_only=True, dtype=DTYPE)

    files = {task: safe_open(str(path), framework="pt", device="cpu") for task, path in checkpoints.items()}
    logging.info("Merge")
    merge(model, files, check_shared=not args.no_check_shared)
    check_dtype(model, DTYPE)
    check_tied_weights(model)

    logging.info(f"Save in {save_path}")
    model.config.dtype = DTYPE
    model.save_pretrained(save_path)
    del model

    logging.info("Reload")
    model = PantaMultiModal.from_pretrained(save_path, local_files_only=True, dtype=DTYPE)
    check_dtype(model, DTYPE)
    check_tied_weights(model)
    check_same_as_checkpoints(model, files)
    config_reloaded = PantaMultiModalConfig.from_pretrained(save_path, local_files_only=True)
    assert config_reloaded.audio_config is not None, "audio_config should be saved"
    logging.info(f"Reload OK: all weights in {DTYPE}, identical to their source checkpoint, decoders lm_head tied")
