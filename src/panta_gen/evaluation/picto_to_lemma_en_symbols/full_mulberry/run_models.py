""" Steps 2-4: translate the english lemmas to french (reference), run Ministral / Panta on the pictograms, score.

    translate : Ministral-3-8B-Instruct (text only, greedy) translates en_lemma -> fr_lemma, for dataset.json,
                and copies fr_lemma into dev.json / test.json
    ministral : Ministral-3-8B-Instruct base, image + prompt (PROMPTS[--prompt]), beam 4
    panta     : Panta checkpoint (--checkpoint), pictogram + prompt, beam 4 (PantaMultiModal.generate)
    score     : BERTScore (camembert-base, layer 9, rescaled as metrics.evaluate_text_generation) + exact match
                after normalisation, globally and per category, for every predictions_<split>_*.json

Usage (from the repo root, HF_HUB_OFFLINE=1, opencv needed for ministral):
    python .../full_mulberry/run_models.py translate
    python .../full_mulberry/run_models.py ministral --split dev --prompt lemma_v1
    python .../full_mulberry/run_models.py panta --split test --prompt train
    python .../full_mulberry/run_models.py score --split test
"""
import argparse
import base64
import json
import re
import unicodedata
from pathlib import Path

import torch
from tqdm import tqdm

from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT

CURRENT_PATH = Path(__file__).resolve().parent
PNG_FOLDER = CURRENT_PATH / "pngs"
PRED_FOLDER = CURRENT_PATH / "predictions"
MINISTRAL_NAME = "mistralai/Ministral-3-8B-Instruct-2512"
TOKENIZER_PATH = CURRENT_PATH.parents[2] / "pre_trained_weights" / MINISTRAL_NAME
PANTA_CHECKPOINT = "instruct_full_model_fsdp_lr2e6_lrdec1e5"

# No mention of pictograms / AAC: it made the model drift ("eight" -> "communication par choix numérotés")
PROMPT_TRANSLATE = (
    "Traduis en français le mot ou l'expression anglaise suivante, sous forme de lemme : nom sans article, "
    "verbe à l'infinitif (\"to ...\" est un verbe). Garde le sens littéral et précis, ne généralise pas. "
    "Réponds uniquement par la traduction.\n"
    "house -> maison\n"
    "to run -> courir\n"
    "rocking chair -> fauteuil à bascule\n"
    "flag Italy -> drapeau de l'Italie\n"
    "country Spain -> Espagne\n"
    "seven -> sept\n"
    "{} ->"
)

PROMPTS = {
    # prompt of the PICTO2TEXT instruct collate used to train Panta
    "train": PROMPT_INSTRUCT_PICTO2TEXT,
    # close to the training prompt, but asking for one word
    "panta_short": "Que signifie ce pictogramme ? Réponds en un seul mot.",
    # prompt of the first 10-example test
    "lemma_v0": "Quel est le mot en français représenté par ce pictogramme ? Réponds par un seul mot.",
    "lemma_v1": (
        "Ce pictogramme provient d'un jeu de symboles de Communication Alternative et Améliorée (CAA). "
        "Donne le lemme français qu'il représente : un nom au singulier sans article, un verbe à l'infinitif "
        "s'il représente une action, ou une courte expression (2 à 3 mots) si un seul mot ne suffit pas. "
        "Réponds uniquement par ce lemme, sans ponctuation ni explication."
    ),
    # lemma_v0 + infinitive for actions + short expression allowed (minimal change)
    "lemma_v3": (
        "Quel est le mot en français représenté par ce pictogramme ? Réponds par un seul mot (ou une expression "
        "très courte si nécessaire), sous forme de lemme : un verbe à l'infinitif si c'est une action, "
        "sinon un nom sans article."
    ),
    "lemma_v2": (
        "Tu es un orthophoniste spécialiste des pictogrammes de Communication Alternative et Améliorée (CAA). "
        "Chaque pictogramme est associé à un mot, comme dans un classeur de communication : un objet, un "
        "aliment, une personne, un lieu, un animal, une action, une émotion, un nombre, un drapeau...\n"
        "Quel est le mot (ou la courte expression) associé à ce pictogramme ? Si l'image montre plusieurs "
        "éléments, donne le concept d'ensemble plutôt qu'un seul élément. Réponds uniquement par le lemme "
        "français : nom au singulier sans article, verbe à l'infinitif pour une action, sans ponctuation."
    ),
}

ARTICLES = r"^(le |la |les |l'|un |une |des |du |de la |de l'|d'|se |s'|c'est |c est )+"


def normalize(text: str) -> str:
    """ Lowercase, first line, no markdown/punctuation/accents, no leading article, ' ' spacing """
    text = text.strip().split("\n")[0].lower().replace("’", "'")
    text = re.sub(r"[*\"«»]", "", text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(ARTICLES, "", text.strip())
    text = re.sub(r"[^\w\s'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_answer(text: str) -> str:
    return re.sub(r"[*\"«»]", "", text.strip().split("\n")[0]).strip().rstrip(".").strip()


def load_split(split: str) -> list[dict]:
    return json.load(open(CURRENT_PATH / f"{split}.json"))


# ---------------------------------------------------------------- Ministral
def load_ministral(device: str):
    from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration
    from transformers.tokenization_mistral_common import MistralCommonBackend
    tokenizer = MistralCommonBackend.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        MINISTRAL_NAME, quantization_config=FineGrainedFP8Config(dequantize=True), dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    return model, tokenizer


@torch.no_grad()
def ministral_generate(model, tokenizer, content: list[dict], device: str, num_beams: int, max_new_tokens: int) -> str:
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                           return_tensors="pt", return_dict=True)
    kwargs = {}
    if "pixel_values" in inputs:
        pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
        kwargs = {"pixel_values": pixel_values,
                  "image_sizes": torch.tensor([pixel_values.shape[-2:]] * pixel_values.shape[0], device=device)}
    output = model.generate(input_ids=inputs["input_ids"].to(device), attention_mask=inputs["attention_mask"].to(device),
                            max_new_tokens=max_new_tokens, do_sample=False, num_beams=num_beams, **kwargs)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def translate(device: str) -> None:
    model, tokenizer = load_ministral(device)
    dataset = load_split("dataset")
    for sample in tqdm(dataset):
        answer = ministral_generate(model, tokenizer, [{"type": "text", "text": PROMPT_TRANSLATE.format(sample["en_lemma"])}],
                                    device, num_beams=4, max_new_tokens=20)
        sample["fr_lemma"] = clean_answer(answer)
    fr = {s["svg_name"]: s["fr_lemma"] for s in dataset}
    for split in ["dataset", "dev", "test"]:
        samples = dataset if split == "dataset" else load_split(split)
        for sample in samples:
            sample["fr_lemma"] = fr[sample["svg_name"]]
        with open(CURRENT_PATH / f"{split}.json", "w") as f:
            json.dump(samples, f, ensure_ascii=False, indent=1)


def run_ministral(split: str, prompt: str, device: str) -> None:
    model, tokenizer = load_ministral(device)
    predictions = {}
    for sample in tqdm(load_split(split)):
        # base64 rather than path: file names with ',' break the file:// uri built by the tokenizer
        image = base64.b64encode((PNG_FOLDER / f"{sample['svg_name']}.png").read_bytes()).decode()
        content = [{"type": "image", "base64": f"data:image/png;base64,{image}"},
                   {"type": "text", "text": PROMPTS[prompt]}]
        predictions[sample["svg_name"]] = ministral_generate(model, tokenizer, content, device, num_beams=4, max_new_tokens=30)
    save_predictions(split, f"ministral_{prompt}", predictions)


# ---------------------------------------------------------------- Panta
def run_panta(split: str, prompt: str, device: str, checkpoint: str) -> None:
    from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import (
        NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME, load_model_instruct
    )
    from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
    from panta_gen.processor.base_processor import PantaProcessor
    processor = PantaProcessor(audio_tokenizer=BiCodecPantaTokenizer(device=device), text_model_name=TEXT_MODEL_NAME,
                               nb_tokens_per_picto=NB_TOKENS_PER_PICTO)
    processor.image_processor.path_to_picto = PNG_FOLDER  # pictos read from pngs/ instead of arasaac.zip
    model = load_model_instruct(checkpoint_name=checkpoint, device=device).to(device).eval()
    dtype = next(model.parameters()).dtype
    predictions = {}
    with torch.no_grad():
        for sample in tqdm(load_split(split)):
            picto = f"{sample['svg_name']}.png"
            inputs = processor(
                text=[processor.apply_chat_template(inputs=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPTS[prompt]}, {"type": "pictos", "pictos_path": [picto]},
                ]}])[0]],
                images=[[picto]], return_tensors="pt", truncation=True, max_length=processor.model_max_length,
            )
            inputs = {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
                      for k, v in inputs.items() if torch.is_tensor(v)}
            output = model.generate(processor=processor, **inputs, generate_text=True, output_picto=False,
                                    output_speech=False, max_length_text=30)
            predictions[sample["svg_name"]] = processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip()
    save_predictions(split, f"panta_{checkpoint}_{prompt}", predictions)


def save_predictions(split: str, name: str, predictions: dict[str, str]) -> None:
    PRED_FOLDER.mkdir(exist_ok=True)
    with open(PRED_FOLDER / f"predictions_{split}_{name}.json", "w") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- Scoring
def score(split: str) -> None:
    from bert_score import score as bert_score
    from panta_gen.evaluation.metrics import BERTSCORE_REFERENCE
    samples = load_split(split)
    refs = [normalize(s["fr_lemma"]) for s in samples]
    results = {}
    for path in sorted(PRED_FOLDER.glob(f"predictions_{split}_*.json")):
        name = path.stem.removeprefix(f"predictions_{split}_")
        predictions = json.load(open(path))
        hyps = [normalize(predictions[s["svg_name"]]) or "vide" for s in samples]
        _, _, f1 = bert_score(hyps, refs, model_type="camembert-base", num_layers=9)
        bert = ((f1 - BERTSCORE_REFERENCE) / (1 - BERTSCORE_REFERENCE)).tolist()
        exact = [float(h == r) for h, r in zip(hyps, refs)]
        per_sample = [{"svg_name": s["svg_name"], "category": s["category"], "en_lemma": s["en_lemma"],
                       "fr_lemma": s["fr_lemma"], "raw": predictions[s["svg_name"]], "hyp": h, "ref": r,
                       "bert_score": b, "exact": e} for s, h, r, b, e in zip(samples, hyps, refs, bert, exact)]
        summary = {"all": {"n": len(samples), "bert_score": sum(bert) / len(bert), "exact": sum(exact) / len(exact)}}
        for cat in ["flag", "country", "verb", "other"]:
            rows = [p for p in per_sample if p["category"] == cat]
            if rows:
                summary[cat] = {"n": len(rows), "bert_score": sum(p["bert_score"] for p in rows) / len(rows),
                                "exact": sum(p["exact"] for p in rows) / len(rows)}
        results[name] = summary
        with open(PRED_FOLDER / f"scored_{split}_{name}.json", "w") as f:
            json.dump({"summary": summary, "samples": per_sample}, f, ensure_ascii=False, indent=1)
    with open(CURRENT_PATH / f"scores_{split}.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    for name, summary in results.items():
        print(f"{name:60s}", " ".join(f"{cat}: BS={v['bert_score']:.3f} EM={v['exact']:.3f} (n={v['n']})"
                                      for cat, v in summary.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["translate", "ministral", "panta", "score"])
    parser.add_argument("--split", default="dev")
    parser.add_argument("--prompt", default="lemma_v1", choices=list(PROMPTS))
    parser.add_argument("--checkpoint", default=PANTA_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.step == "translate":
        translate(args.device)
    elif args.step == "ministral":
        run_ministral(args.split, args.prompt, args.device)
    elif args.step == "panta":
        run_panta(args.split, args.prompt, args.device, args.checkpoint)
    else:
        score(args.split)
