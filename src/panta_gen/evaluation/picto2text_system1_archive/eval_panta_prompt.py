""" Picto -> text transcription with a Panta instruct checkpoint: prompt search (0 to 5 shots), same protocol as
eval_prompt_few_shot.py (Ministral prompting).

Pictograms are given as images (pictos_path_input), few-shot examples come from train.json (same fixed SHOT_ORDER as
eval_prompt_few_shot.py) as previous user / assistant turns, prompts are tuned on dev.json and the final choice is
reported on test.json. Beam search 4 (hard-coded in PantaMultiModal.generate).

Usage (from the repo root):
    python src/panta_gen/evaluation/picto2text_system1/eval_panta_prompt.py --split dev \
        --checkpoint instruct_full_model_fsdp_lr1e6_lrdec1e5 --configs all
"""
import argparse
import json
import logging
from pathlib import Path

import torch

from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT
from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import (
    NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME, load_model_instruct
)
from panta_gen.evaluation.metrics import evaluate_text_generation
from panta_gen.evaluation.picto2text_system1.eval_prompt_few_shot import SHOT_ORDER, clean_answer
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CURRENT_PATH = Path(__file__).resolve().parent
OUTPUT_FOLDER = CURRENT_PATH / "results_panta_prompt"
MAX_LENGTH_TEXT = 80

# ---------------------------------------------------------------- prompts
# [train] prompt of the PICTO2TEXT instruct collate (training prompt)
PROMPT_TRAIN = PROMPT_INSTRUCT_PICTO2TEXT

# [train_simple] training prompt + short constraint on the answer (keeps the trained anchor)
PROMPT_TRAIN_SIMPLE = (
    PROMPT_INSTRUCT_PICTO2TEXT + " Réponds uniquement par une phrase simple en français qui suit les pictogrammes "
    "dans l'ordre."
)

# [simple] transcription instruction only
PROMPT_SIMPLE = (
    "Transcris la suite de pictogrammes suivante en une phrase en français. Réponds uniquement avec la phrase."
)

# [plain] "fais simple", same as the prompt kept for Ministral, without the mention of lemmas
PROMPT_PLAIN = (
    "Tu transcris des pictogrammes en français. Fais simple : écris une seule phrase courte et naturelle, avec des "
    "mots simples, qui suit les pictogrammes dans l'ordre. Ajoute seulement les petits mots nécessaires (articles, "
    "prépositions, conjugaison). N'ajoute aucune idée qui n'est pas dans les pictogrammes, n'explique rien, ne "
    "corrige rien. Si le dernier pictogramme est un point d'interrogation, c'est une question.\n"
    "Réponds uniquement avec la phrase."
)

PROMPTS = {"train": PROMPT_TRAIN, "train_simple": PROMPT_TRAIN_SIMPLE, "simple": PROMPT_SIMPLE, "plain": PROMPT_PLAIN}

# Position of the prompt in the user turn: before the pictos (as in training) or after
ORDERS = ["before", "after"]


def user_turn(prompt: str, pictos_path: list[str], order: str) -> dict:
    content = [{"type": "text", "text": prompt}, {"type": "pictos", "pictos_path": pictos_path}]
    return {"role": "user", "content": content if order == "before" else content[::-1]}


def build_messages(sample: dict, shots: list[dict], prompt: str, order: str) -> tuple[list[dict], list[str]]:
    """ Few-shot as previous user / assistant turns (the chat template allows only one pictos list per message).

    Returns:
        tuple[list[dict], list[str]]: messages, all pictos in order of appearance (image features are scattered
        sequentially on the [IMG] tokens)
    """
    messages, pictos = [], []
    for s in shots:
        messages += [user_turn(prompt, s["pictos_path_input"], order),
                     {"role": "assistant", "content": [{"type": "text", "text": s["sentence"]}]}]
        pictos += s["pictos_path_input"]
    messages.append(user_turn(prompt, sample["pictos_path_input"], order))
    return messages, pictos + sample["pictos_path_input"]


@torch.no_grad()
def generate(model, processor: PantaProcessor, messages: list[dict], pictos: list[str], device: str) -> str:
    inputs = processor(
        text=[processor.apply_chat_template(inputs=messages)[0]],
        images=[pictos],
        return_tensors="pt",
        truncation=True,
        max_length=processor.model_max_length,
    )
    dtype = next(model.parameters()).dtype
    inputs = {
        key: value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
        for key, value in inputs.items() if torch.is_tensor(value)
    }
    output = model.generate(
        processor=processor, **inputs, generate_text=True, output_picto=False, output_speech=False,
        max_length_text=MAX_LENGTH_TEXT,
    )
    return processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip()


def all_configs() -> dict[str, dict]:
    return {f"{prompt}_{order}_{k}shot": {"prompt": prompt, "order": order, "k": k}
            for prompt in PROMPTS for order in ORDERS for k in range(6)}


def main(split: str, checkpoint: str, config_names: list[str], device: str) -> None:
    train = json.load(open(CURRENT_PATH / "train.json"))
    data = json.load(open(CURRENT_PATH / f"{split}.json"))
    configs = all_configs()
    if config_names != ["all"]:
        configs = {name: configs[name] for name in config_names}
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=device),
        text_model_name=TEXT_MODEL_NAME,
        nb_tokens_per_picto=NB_TOKENS_PER_PICTO,
    )
    model = load_model_instruct(checkpoint_name=checkpoint, device=device).to(device).eval()
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    refs = [s["sentence"] for s in data]
    summary = {}
    for name, cfg in configs.items():
        shots = [train[i] for i in SHOT_ORDER[:cfg["k"]]]
        raws = [generate(model, processor, *build_messages(s, shots, PROMPTS[cfg["prompt"]], cfg["order"]), device)
                for s in data]
        hyps = [clean_answer(raw) for raw in raws]
        scores = evaluate_text_generation(refs, hyps)
        summary[name] = scores
        print(name, {k: round(v, 4) for k, v in scores.items()}, flush=True)
        with open(OUTPUT_FOLDER / f"{split}_{checkpoint}_{name}.json", "w") as f:
            json.dump({"checkpoint": checkpoint, "config": cfg, "scores": scores, "outputs": [
                {"lemmas": " | ".join(s["lemmas"]), "ref": r, "hyp": h, "raw": raw}
                for s, r, h, raw in zip(data, refs, hyps, raws)
            ]}, f, ensure_ascii=False, indent=1)
    with open(OUTPUT_FOLDER / f"{split}_{checkpoint}_summary.json", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--checkpoint", default="instruct_full_model_fsdp_lr1e6_lrdec1e5")
    parser.add_argument("--configs", nargs="+", default=["all"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    main(args.split, args.checkpoint, args.configs, args.device)
