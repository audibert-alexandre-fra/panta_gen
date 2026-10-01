""" Picto -> text transcription with the base Ministral-3-8B-Instruct-2512 by prompting (0 to 5 shots).

Pictograms are given as their french ARASAAC lemmas, few-shot examples come from train.json, prompts are tuned on
dev.json and the final choice is reported on test.json.

Usage (from the repo root):
    python src/panta_gen/evaluation/picto2text_system1/eval_prompt_few_shot.py --split dev --configs all
"""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration
from transformers.tokenization_mistral_common import MistralCommonBackend

from panta_gen.evaluation.metrics import evaluate_text_generation

CURRENT_PATH = Path(__file__).resolve().parent
MODEL_NAME = "mistralai/Ministral-3-8B-Instruct-2512"
TOKENIZER_PATH = CURRENT_PATH.parent.parent / "pre_trained_weights" / MODEL_NAME
OUTPUT_FOLDER = CURRENT_PATH / "results_prompt"
SEP = " | "

# ---------------------------------------------------------------- prompts
PROMPT_SIMPLE = (
    "Transcris la suite de pictogrammes suivante en une phrase en français. "
    "Chaque pictogramme est donné par son lemme, séparés par \"|\". Réponds uniquement avec la phrase."
)

PROMPT_AAC = (
    "Tu es un expert en Communication Alternative et Améliorée (CAA). Une personne a écrit une phrase à l'aide de "
    "pictogrammes ARASAAC. Chaque pictogramme est donné par son lemme en français (forme de base : verbe à "
    "l'infinitif, nom au singulier...), les lemmes sont séparés par \"|\".\n"
    "Ta tâche : retrouver la phrase française, naturelle et grammaticalement correcte, que la personne voulait dire.\n"
    "Règles :\n"
    "- conjugue les verbes, accorde les noms et adjectifs, ajoute les articles et prépositions nécessaires ;\n"
    "- les lemmes sont parfois approximatifs (pictogramme le plus proche du mot voulu) : interprète le sens "
    "(par exemple \"égal\" signifie souvent \"être\", \"+\" marque une répétition ou un passé, \"?\" une question) ;\n"
    "- reste fidèle au sens et à l'ordre des pictogrammes, n'invente pas d'information ;\n"
    "- réponds uniquement avec la phrase, sans guillemets ni explication."
)

PROMPT_PLAIN = (
    "Tu transcris des pictogrammes en français. Chaque pictogramme est donné par son lemme, séparés par \"|\".\n"
    "Fais simple : écris une seule phrase courte et naturelle, avec des mots simples, qui suit les pictogrammes "
    "dans l'ordre. Ajoute seulement les petits mots nécessaires (articles, prépositions, conjugaison). "
    "N'ajoute aucune idée qui n'est pas dans les pictogrammes, n'explique rien, ne corrige rien. "
    "Si le dernier pictogramme est \"?\", c'est une question.\n"
    "Réponds uniquement avec la phrase."
)

PROMPTS = {"simple": PROMPT_SIMPLE, "aac": PROMPT_AAC, "plain": PROMPT_PLAIN}

# Few-shot order: diverse origins first (index in train.json)
SHOT_ORDER = [5, 8, 6, 0, 3, 7, 9, 1, 4, 10, 2]


def lemmas_str(sample: dict) -> str:
    return SEP.join(lemma.strip() for lemma in sample["lemmas"])


def build_messages(sample: dict, shots: list[dict], prompt: str, shot_style: str) -> list[dict]:
    """ shot_style: 'chat' (user/assistant turns) or 'inline' (examples written in the system prompt) """
    if shot_style == "inline" and shots:
        examples = "\n".join(f"Pictogrammes : {lemmas_str(s)}\nPhrase : {s['sentence']}" for s in shots)
        system = prompt + "\n\nExemples :\n" + examples
        return [{"role": "system", "content": system}, {"role": "user", "content": f"Pictogrammes : {lemmas_str(sample)}\nPhrase :"}]
    messages = [{"role": "system", "content": prompt}]
    for s in shots:
        messages += [{"role": "user", "content": lemmas_str(s)}, {"role": "assistant", "content": s["sentence"]}]
    return messages + [{"role": "user", "content": lemmas_str(sample)}]


def load_model(device: str):
    tokenizer = MistralCommonBackend.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_NAME, quantization_config=FineGrainedFP8Config(dequantize=True), dtype=torch.bfloat16, device_map=device,
    )
    return model.eval(), tokenizer


@torch.no_grad()
def generate(model, tokenizer, messages: list[dict], device: str, num_beams: int) -> str:
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt", return_dict=True)
    input_ids = inputs["input_ids"].to(device)
    output = model.generate(input_ids=input_ids, attention_mask=inputs["attention_mask"].to(device),
                            max_new_tokens=80, do_sample=False, num_beams=num_beams)
    answer = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    return clean_answer(answer)


def clean_answer(answer: str) -> str:
    """ Keep the first line, drop markdown / quotes / trailing comments in parentheses """
    answer = answer.strip().split("\n")[0]
    answer = re.sub(r"\s*\*?\(.*?\)\*?\s*$", "", answer)
    answer = answer.replace("*", "").replace("\u201c", "").replace("\u201d", "")
    return answer.strip().strip('"«» ').strip()


def all_configs() -> dict[str, dict]:
    configs = {}
    for prompt in PROMPTS:
        for style in ["chat", "inline"]:
            for k in range(6):
                if k == 0 and style == "inline":
                    continue
                configs[f"{prompt}_{style}_{k}shot"] = {"prompt": prompt, "style": style, "k": k}
    return configs


def main(split: str, config_names: list[str], device: str, num_beams: int) -> None:
    train = json.load(open(CURRENT_PATH / "train.json"))
    data = json.load(open(CURRENT_PATH / f"{split}.json"))
    configs = all_configs()
    if config_names != ["all"]:
        configs = {name: configs[name] for name in config_names}
    model, tokenizer = load_model(device)
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    summary = {}
    for name, cfg in configs.items():
        shots = [train[i] for i in SHOT_ORDER[:cfg["k"]]]
        hyps = [generate(model, tokenizer, build_messages(s, shots, PROMPTS[cfg["prompt"]], cfg["style"]), device, num_beams) for s in data]
        refs = [s["sentence"] for s in data]
        scores = evaluate_text_generation(refs, hyps)
        summary[name] = scores
        print(name, {k: round(v, 4) for k, v in scores.items()}, flush=True)
        with open(OUTPUT_FOLDER / f"{split}_beam{num_beams}_{name}.json", "w") as f:
            json.dump({"config": cfg, "scores": scores, "outputs": [{"lemmas": lemmas_str(s), "ref": r, "hyp": h}
                       for s, r, h in zip(data, refs, hyps)]}, f, ensure_ascii=False, indent=1)
    with open(OUTPUT_FOLDER / f"{split}_beam{num_beams}_summary.json", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--configs", nargs="+", default=["all"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_beams", type=int, default=4, help="4 = same as PantaMultiModal.generate for text")
    args = parser.parse_args()
    main(args.split, args.configs, args.device, args.num_beams)
