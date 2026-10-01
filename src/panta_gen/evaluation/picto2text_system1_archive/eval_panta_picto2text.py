""" Picto -> text transcription with Panta instruct checkpoints on picto2text_system1, to compare with
eval_prompt_few_shot.py (Ministral prompting). Same prompt as the PICTO2TEXT instruct collate
(PROMPT_INSTRUCT_PICTO2TEXT), text only, beam search 4 (PantaMultiModal.generate).

Usage (from the repo root):
    python src/panta_gen/evaluation/picto2text_system1/eval_panta_picto2text.py --split test \
        --checkpoints instruct_full_model_fsdp_lr2e6_lrdec1e5 picto_to_text_adapter_instruct_4e5 picto_to_text_ft_instruct_7e6
"""
import argparse
import gc
import json
import logging
from pathlib import Path

import torch

from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT
from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import (
    NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME, load_model_instruct
)
from panta_gen.evaluation.metrics import evaluate_text_generation
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CURRENT_PATH = Path(__file__).resolve().parent
OUTPUT_FOLDER = CURRENT_PATH / "results_panta"
MAX_LENGTH_TEXT = 80


@torch.no_grad()
def transcribe(model, processor: PantaProcessor, pictos_path: list[str], device: str) -> str:
    inputs = processor(
        text=[processor.apply_chat_template(inputs=[{"role": "user", "content": [
            {"type": "text", "text": PROMPT_INSTRUCT_PICTO2TEXT},
            {"type": "pictos", "pictos_path": pictos_path},
        ]}])[0]],
        images=[pictos_path],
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


def main(split: str, checkpoints: list[str], device: str) -> None:
    data = json.load(open(CURRENT_PATH / f"{split}.json"))
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=device),
        text_model_name=TEXT_MODEL_NAME,
        nb_tokens_per_picto=NB_TOKENS_PER_PICTO,
    )
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    for checkpoint in checkpoints:
        model = load_model_instruct(checkpoint_name=checkpoint, device=device).to(device).eval()
        hyps = [transcribe(model, processor, s["pictos_path_input"], device) for s in data]
        refs = [s["sentence"] for s in data]
        scores = evaluate_text_generation(refs, hyps)
        print(checkpoint, {k: round(v, 4) for k, v in scores.items()}, flush=True)
        with open(OUTPUT_FOLDER / f"{split}_{checkpoint}.json", "w") as f:
            json.dump({"checkpoint": checkpoint, "scores": scores, "outputs": [
                {"lemmas": " | ".join(s["lemmas"]), "ref": r, "hyp": h} for s, r, h in zip(data, refs, hyps)
            ]}, f, ensure_ascii=False, indent=1)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    main(args.split, args.checkpoints, args.device)
