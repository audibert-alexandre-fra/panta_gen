""" Same test as eval_picto_to_lemma.py, with the base Ministral-3-8B-Instruct-2512 (its own vision tower, no Panta
training): each PNG of pngs/ is given alone as an image, with the same two prompts, beam search 4.

The PNGs are first flattened on a white background in RGB (same as convert_png_image for Panta), in pngs_rgb/.

Usage (from the repo root, after eval_picto_to_lemma.py so that pngs/ and results.json exist):
    python src/panta_gen/evaluation/picto_to_lemma_en_symbols/eval_picto_to_lemma_ministral.py
"""
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration
from transformers.tokenization_mistral_common import MistralCommonBackend

from panta_gen.evaluation.picto_to_lemma_en_symbols.eval_picto_to_lemma import PNG_FOLDER, PROMPTS
from panta_gen.processor.image_processor import convert_png_image

CURRENT_PATH = Path(__file__).resolve().parent
MODEL_NAME = "mistralai/Ministral-3-8B-Instruct-2512"
TOKENIZER_PATH = CURRENT_PATH.parent.parent / "pre_trained_weights" / MODEL_NAME
RGB_FOLDER = CURRENT_PATH / "pngs_rgb"
NAME = "ministral_3_8b_instruct"


@torch.no_grad()
def describe(model, tokenizer, image_path: Path, prompt: str, device: str) -> str:
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "path": str(image_path)}, {"type": "text", "text": prompt}]}],
        tokenize=True, return_tensors="pt", return_dict=True,
    )
    pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
    output = model.generate(
        input_ids=inputs["input_ids"].to(device),
        attention_mask=inputs["attention_mask"].to(device),
        pixel_values=pixel_values,
        image_sizes=torch.tensor([pixel_values.shape[-2:]] * pixel_values.shape[0], device=device),
        max_new_tokens=40, do_sample=False, num_beams=4,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main(device: str = "cuda") -> None:
    results = json.load(open(CURRENT_PATH / "results.json"))
    RGB_FOLDER.mkdir(exist_ok=True)
    tokenizer = MistralCommonBackend.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_NAME, quantization_config=FineGrainedFP8Config(dequantize=True), dtype=torch.bfloat16, device_map=device,
    ).eval()
    for result in results:
        path_rgb = RGB_FOLDER / f"{result['svg_name']}.png"
        convert_png_image(str(PNG_FOLDER / f"{result['svg_name']}.png")).save(path_rgb)
        for prompt_name, prompt in PROMPTS.items():
            result[f"{NAME}|{prompt_name}"] = describe(model, tokenizer, path_rgb, prompt, device)
        print(result["svg_name"], {k: v for k, v in result.items() if k.startswith(NAME)}, flush=True)
    with open(CURRENT_PATH / "results.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
