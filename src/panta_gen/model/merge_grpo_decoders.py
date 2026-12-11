""" Build a deployable model: the SFT checkpoint (full model) with its two decoders replaced by GRPO checkpoints, saved in
float32 with save_pretrained, then reloaded and checked (same checks as merge_checkpoints.py).

    - every weight comes from the SFT checkpoint (training/checkpoints/<sft>.safetensors, full model),
    - except decoder_audio.* from the audio GRPO checkpoint (save_decoder_audio: decoder_audio only),
    - and decoder_picto.* from the picto GRPO checkpoint (save_decoder_picto: decoder_picto only).
The tied lm_head of the decoders are not saved in the checkpoints: read under the name of their embedding (TIED_NAMES).

Defaults: SFT grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5, audio grpoA_lr2.5e-06_b0.02_u0.25_step_2000 (best WER of the audio
grid), picto grpo7_min_b0.05_L0.75_step_2000 (grid v7, reconstruction min).

Usage (from src/panta_gen/model/): python merge_grpo_decoders.py [--sft NAME] [--audio NAME] [--picto NAME] [--save_path PATH]
"""
import argparse
import logging
from pathlib import Path

import torch
from safetensors import safe_open

from panta_gen.model.merge_checkpoints import get_tensor
from panta_gen.model.model import PantaMultiModal, PantaMultiModalConfig
from panta_gen.model.save_reload_model import check_dtype, check_tied_weights

DTYPE = torch.float32
CURRENT_PATH = Path(__file__).resolve().parent.parent
CHECKPOINTS_PATH = CURRENT_PATH / "training" / "checkpoints"
PREFIXES = {"audio": "decoder_audio.", "picto": "decoder_picto."}


def source_of(name: str) -> str:
    """ Checkpoint that provides this weight: audio / picto GRPO for the decoders, sft otherwise """
    for source, prefix in PREFIXES.items():
        if name.startswith(prefix):
            return source
    return "sft"


@torch.no_grad()
def merge(model: PantaMultiModal, files: dict) -> None:
    counts = {source: 0 for source in files}
    for name, tensor in model.state_dict().items():
        source = source_of(name)
        tensor.copy_(get_tensor(files[source], name))
        counts[source] += 1
    logging.info(f"Weights taken from each checkpoint: {counts}")
    model.tie_weights_hand()


@torch.no_grad()
def check_same_as_checkpoints(model: PantaMultiModal, files: dict) -> None:
    """ Every weight is exactly the one of its source checkpoint, and the decoders really differ from the SFT ones """
    different = [name for name, tensor in model.state_dict().items()
                 if not torch.equal(tensor, get_tensor(files[source_of(name)], name).to(tensor.dtype))]
    assert not different, f"{len(different)} tensors are different from their checkpoint, e.g. {different[:10]}"
    for source, prefix in PREFIXES.items():
        changed = sum(not torch.equal(get_tensor(files[source], name), get_tensor(files["sft"], name))
                      for name in model.state_dict() if name.startswith(prefix))
        assert changed > 0, f"{prefix} identical to the SFT: wrong {source} checkpoint?"
        logging.info(f"{prefix}: {changed} tensors differ from the SFT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sft", default="grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5", help="Full model checkpoint in training/checkpoints")
    parser.add_argument("--audio", default="grpoA_lr2.5e-06_b0.02_u0.25_step_2000", help="decoder_audio checkpoint in training/checkpoints")
    parser.add_argument("--picto", default="grpo7_min_b0.05_L0.75_step_2000", help="decoder_picto checkpoint in training/checkpoints")
    parser.add_argument("--base", default=str(CURRENT_PATH / "pre_trained_weights" / "instruct_merged_fp32"),
                        help="Model saved with save_pretrained, gives the config/architecture (its weights are overwritten)")
    parser.add_argument("--save_path", default=str(CURRENT_PATH / "pre_trained_weights" / "instruct_grpo_audio_wer_picto_min_fp32"))
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    save_path = Path(args.save_path)
    assert not save_path.exists(), f"{save_path} already exists, remove it or change --save_path"
    checkpoints = {"sft": args.sft, "audio": args.audio, "picto": args.picto}
    paths = {source: CHECKPOINTS_PATH / f"{name}.safetensors" for source, name in checkpoints.items()}
    for source, path in paths.items():
        assert path.exists(), f"Checkpoint {source} not found: {path}"
        logging.info(f"{source}: {path.name}")
    files = {source: safe_open(str(path), framework="pt", device="cpu") for source, path in paths.items()}
    for source, prefix in PREFIXES.items():
        foreign = [key for key in files[source].keys() if not key.startswith(prefix)]
        assert not foreign, f"The {source} checkpoint has weights outside {prefix}: {foreign[:5]}"

    logging.info(f"Build from {args.base}")
    model = PantaMultiModal.from_pretrained(args.base, local_files_only=True, dtype=DTYPE)
    merge(model, files)
    check_dtype(model, DTYPE)
    check_tied_weights(model)

    logging.info(f"Save in {save_path}")
    model.config.dtype = DTYPE
    model.save_pretrained(save_path)
    (save_path / "merge_sources.txt").write_text("".join(f"{source}: {name}\n" for source, name in checkpoints.items()))
    del model

    logging.info("Reload")
    model = PantaMultiModal.from_pretrained(save_path, local_files_only=True, dtype=DTYPE)
    check_dtype(model, DTYPE)
    check_tied_weights(model)
    check_same_as_checkpoints(model, files)
    config_reloaded = PantaMultiModalConfig.from_pretrained(save_path, local_files_only=True)
    assert config_reloaded.audio_config is not None, "audio_config should be saved"
    logging.info(f"Reload OK: SFT {args.sft} + decoder_audio {args.audio} + decoder_picto {args.picto}, all in {DTYPE}, decoders lm_head tied")
