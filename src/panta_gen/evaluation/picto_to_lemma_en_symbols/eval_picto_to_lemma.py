""" Single pictogram -> lemma with Panta checkpoints, on symbols from EN-symbols/ (SVG, english file names).

For each of the N sampled symbols, the SVG is rendered to a 224x224 PNG (pngs/), fed alone to each checkpoint with two
prompts, and the generated text is saved next to the SVG name (the reference, in english).
    - "train": PROMPT_INSTRUCT_PICTO2TEXT, the prompt of the PICTO2TEXT instruct collate used at training
    - "lemma": a prompt asking for the single french word of the pictogram

Needs resvg-py only to render the SVGs (uv pip install resvg-py), the PNGs are then reused.

Usage (from the repo root):
    python src/panta_gen/evaluation/picto_to_lemma_en_symbols/eval_picto_to_lemma.py
"""
import argparse
import gc
import io
import json
import random
import re
from pathlib import Path

import torch
from PIL import Image

from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT
from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import (
    NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME, load_model_instruct
)
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

CURRENT_PATH = Path(__file__).resolve().parent
SYMBOLS_FOLDER = CURRENT_PATH.parent.parent.parent.parent / "EN-symbols"
PNG_FOLDER = CURRENT_PATH / "pngs"
SEED = 0
CHECKPOINTS = [
    "instruct_full_model_fsdp_lr2e6_lrdec1e5",
    "picto_to_text_adapter_instruct_4e5",
    "picto_to_text_ft_instruct_7e6",
]
PROMPTS = {
    "train": PROMPT_INSTRUCT_PICTO2TEXT,
    "lemma": "Quel est le mot en français représenté par ce pictogramme ? Réponds par un seul mot.",
}


def sample_symbols(nb: int) -> list[str]:
    """ Random simple names (letters and '_' only, no flags, no variants like _1a) """
    names = sorted(p.stem for p in SYMBOLS_FOLDER.glob("*.svg"))
    names = [n for n in names if re.fullmatch(r"[A-Za-z_]+", n) and not n.startswith("flag_")]
    return random.Random(SEED).sample(names, nb)


def render_png(name: str) -> str:
    """ EN-symbols/<name>.svg -> pngs/<name>.png (224x224, transparency kept, removed by convert_png_image) """
    path_png = PNG_FOLDER / f"{name}.png"
    if not path_png.exists():
        import resvg_py
        png = resvg_py.svg_to_bytes(svg_path=str(SYMBOLS_FOLDER / f"{name}.svg"), width=224, height=224)
        Image.open(io.BytesIO(bytes(png))).save(path_png)
    return path_png.name


@torch.no_grad()
def transcribe(model, processor: PantaProcessor, picto: str, prompt: str, device: str) -> str:
    inputs = processor(
        text=[processor.apply_chat_template(inputs=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "pictos", "pictos_path": [picto]},
        ]}])[0]],
        images=[[picto]],
        return_tensors="pt",
        truncation=True,
        max_length=processor.model_max_length,
    )
    dtype = next(model.parameters()).dtype
    inputs = {
        key: value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
        for key, value in inputs.items() if torch.is_tensor(value)
    }
    output = model.generate(processor=processor, **inputs, generate_text=True, output_picto=False,
                            output_speech=False, max_length_text=40)
    return processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip()


def main(nb: int, device: str) -> None:
    PNG_FOLDER.mkdir(exist_ok=True)
    names = sample_symbols(nb)
    pictos = [render_png(name) for name in names]
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=device),
        text_model_name=TEXT_MODEL_NAME,
        nb_tokens_per_picto=NB_TOKENS_PER_PICTO,
    )
    # Pictos are read from pngs/ instead of arasaac.zip
    processor.image_processor.path_to_picto = PNG_FOLDER
    results = [{"svg_name": name} for name in names]
    for checkpoint in CHECKPOINTS:
        model = load_model_instruct(checkpoint_name=checkpoint, device=device).to(device).eval()
        for result, picto in zip(results, pictos):
            for prompt_name, prompt in PROMPTS.items():
                result[f"{checkpoint}|{prompt_name}"] = transcribe(model, processor, picto, prompt, device)
            print(result["svg_name"], {k: v for k, v in result.items() if k.startswith(checkpoint)}, flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with open(CURRENT_PATH / "results.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    main(args.nb, args.device)
