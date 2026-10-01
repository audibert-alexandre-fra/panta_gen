""" Picto -> text few-shot evaluation on corpus_medical_v2.json: Ministral-3-8B-Instruct (prompting) vs Panta checkpoints,
0 to 10 shots, averaged over several seeds.

Data: corpus_medical_v2.json (250 sentences, reference = "src", input = "pictos" ARASAAC ids). A fixed split
(SPLIT_SEED) puts N_POOL sentences aside as the few-shot pool, the rest is the test set (the same for every seed and
model). For a seed s, the pool is shuffled with random.Random(s) and k-shot = the first k examples of that order, so the
seeds change which examples are chosen and in which order; the orders are the same for every model.

Models:
  - mistral : Ministral-3-8B-Instruct-2512 without training, pictos given as their french ARASAAC lemmas joined by " | ",
              [plain] system prompt, few-shot = previous user / assistant turns.
  - Panta checkpoints : pictos given as images, [plain] prompt repeated in each user turn, after the pictos when k >= 1
              and before them in 0-shot. The training prompt PROMPT_INSTRUCT_PICTO2TEXT in 0-shot is also reported.
Beam search 4 and 80 new tokens max for everyone, same post-processing (clean_answer).

Outputs (in OUTPUT_FOLDER):
  - <model>/seed<s>/<config>.json : config, scores and outputs sentence by sentence (already existing files are skipped,
    so a job can be relaunched after a timeout)
  - rapport.txt : one table per seed, then the mean and std over seeds

Usage (from the repo root):
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py                # 3 models, 5 seeds
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --models mistral
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --report_only
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --download_only  # Ministral in pre_trained_weights
"""
import argparse
import gc
import json
import logging
import random
import re
import statistics
from pathlib import Path

import torch

CURRENT_PATH = Path(__file__).resolve().parent
CORPUS_JSON = CURRENT_PATH / "corpus_medical_v2.json"
OUTPUT_FOLDER = CURRENT_PATH / "results"
REPORT_TXT = CURRENT_PATH / "rapport.txt"

MISTRAL = "mistral"
MISTRAL_REPO = "mistralai/Ministral-3-8B-Instruct-2512"
# Local copy of the HF repo (compute nodes of Jean Zay have no internet): filled by --download_only on a login node
MISTRAL_PATH = CURRENT_PATH.parent.parent / "pre_trained_weights" / MISTRAL_REPO
MISTRAL_IGNORE = ["consolidated.safetensors", "params.json"]  # mistral-format duplicate of the HF weights
PANTA_CHECKPOINTS = ["instruct_full_model_fsdp_lr1e6_lrdec1e5", "picto_to_text_ft_instruct_7e6"]
MODEL_LABELS = {
    MISTRAL: "Mistral (lemmes)",
    "instruct_full_model_fsdp_lr1e6_lrdec1e5": "Panta lr1e6_lrdec1e5",
    "picto_to_text_ft_instruct_7e6": "Panta picto_to_text_ft_7e6",
}
SPLIT_SEED = 42
N_POOL = 10
MAX_SHOTS = 10
SEEDS = [0, 1, 2, 3, 4]
NUM_BEAMS = 4
MAX_NEW_TOKENS = 80
SEP = " | "
METRICS = ["BERT_SCORE", "BLEU", "METEOR", "WER"]

_PLAIN_BODY = (
    "Fais simple : écris une seule phrase courte et naturelle, avec des mots simples, qui suit les pictogrammes "
    "dans l'ordre. Ajoute seulement les petits mots nécessaires (articles, prépositions, conjugaison). "
    "N'ajoute aucune idée qui n'est pas dans les pictogrammes, n'explique rien, ne corrige rien. "
)
# [plain] for Mistral: pictograms given as their lemmas
PROMPT_PLAIN_LEMMAS = (
    "Tu transcris des pictogrammes en français. Chaque pictogramme est donné par son lemme, séparés par \"|\".\n"
    + _PLAIN_BODY + "Si le dernier pictogramme est \"?\", c'est une question.\nRéponds uniquement avec la phrase."
)
# [plain] for Panta: pictograms given as images
PROMPT_PLAIN_IMAGES = (
    "Tu transcris des pictogrammes en français. " + _PLAIN_BODY
    + "Si le dernier pictogramme est un point d'interrogation, c'est une question.\nRéponds uniquement avec la phrase."
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ----------------------------------------------------------------------------------------------------------------- data
def load_data() -> tuple[list[dict], list[dict]]:
    """ Returns (few-shot pool, test). Each sample: id, sentence (= src), pictos_path_input, lemmas """
    from panta_gen.evaluation.eval_instruct_baseline_ministral import load_lemmas, to_lemmas
    from panta_gen.evaluation.eval_instruct_test import to_picto_path

    lemmas = load_lemmas()
    samples = []
    for entry in json.load(open(CORPUS_JSON)):
        pictos = to_picto_path(entry["pictos"])
        samples.append({"id": entry["id"], "sentence": entry["src"], "pictos_path_input": pictos,
                        "lemmas": to_lemmas(pictos, lemmas)})
    random.Random(SPLIT_SEED).shuffle(samples)
    return samples[:N_POOL], samples[N_POOL:]


def seed_order(seed: int) -> list[int]:
    """ Order of the few-shot pool for a seed (k-shot = the first k), the same for every model """
    order = list(range(N_POOL))
    random.Random(seed).shuffle(order)
    return order


def get_shots(pool: list[dict], seed: int, k: int) -> list[dict]:
    return [pool[i] for i in seed_order(seed)[:k]]


def lemmas_str(sample: dict) -> str:
    return SEP.join(lemma.strip() for lemma in sample["lemmas"])


def clean_answer(answer: str) -> str:
    """ Keep the first line, drop markdown / quotes / trailing comments in parentheses """
    answer = answer.strip().split("\n")[0]
    answer = re.sub(r"\s*\*?\(.*?\)\*?\s*$", "", answer)
    answer = answer.replace("*", "").replace("“", "").replace("”", "")
    return answer.strip().strip('"«» ').strip()


def configs_of(model_name: str, shots_list: list[int]) -> dict[str, dict]:
    configs = {} if model_name == MISTRAL else {"train_0shot": {"prompt": "train", "k": 0, "prompt_after": False}}
    for k in shots_list:
        configs[f"plain_{k}shot"] = {"prompt": "plain", "k": k, "prompt_after": k > 0}
    return configs


def result_path(model_name: str, seed: int, config_name: str) -> Path:
    return OUTPUT_FOLDER / model_name / f"seed{seed}" / f"{config_name}.json"


def score_and_save(path: Path, model_name: str, config: dict, data: list[dict], raws: list[str]) -> None:
    from panta_gen.evaluation.metrics import evaluate_text_generation

    refs = [s["sentence"] for s in data]
    hyps = [clean_answer(raw) for raw in raws]
    scores = evaluate_text_generation(refs, hyps)
    logging.info(f"{model_name} {path.parent.name} {path.stem} {({k: round(v, 4) for k, v in scores.items()})}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"model": model_name, "config": config, "scores": scores, "outputs": [
            {"id": s["id"], "lemmas": lemmas_str(s), "ref": r, "hyp": h, "raw": raw}
            for s, r, h, raw in zip(data, refs, hyps, raws)
        ]}, f, ensure_ascii=False, indent=1)


# -------------------------------------------------------------------------------------------------------------- mistral
def mistral_messages(sample: dict, shots: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": PROMPT_PLAIN_LEMMAS}]
    for s in shots:
        messages += [{"role": "user", "content": lemmas_str(s)}, {"role": "assistant", "content": s["sentence"]}]
    return messages + [{"role": "user", "content": lemmas_str(sample)}]


def download_mistral() -> None:
    """ Download the HF-format weights + tokenizer of Ministral in MISTRAL_PATH (needs internet) """
    from huggingface_hub import snapshot_download
    snapshot_download(MISTRAL_REPO, local_dir=str(MISTRAL_PATH), ignore_patterns=MISTRAL_IGNORE)
    logging.info(f"{MISTRAL_REPO} downloaded in {MISTRAL_PATH}")


def load_mistral(device: str):
    """ Load the FP8 checkpoint dequantized in bfloat16 from MISTRAL_PATH (same as PantaTextGenerator) """
    from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration
    from transformers.tokenization_mistral_common import MistralCommonBackend

    if not (MISTRAL_PATH / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"No weights in {MISTRAL_PATH}: run this script with --download_only on a node with "
                                f"internet first")
    tokenizer = MistralCommonBackend.from_pretrained(str(MISTRAL_PATH), local_files_only=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(MISTRAL_PATH), quantization_config=FineGrainedFP8Config(dequantize=True), dtype=torch.bfloat16,
        device_map=device, local_files_only=True,
    ).eval()

    @torch.no_grad()
    def generate(sample: dict, shots: list[dict], config: dict) -> str:
        inputs = tokenizer.apply_chat_template(mistral_messages(sample, shots), tokenize=True, return_tensors="pt",
                                               return_dict=True)
        input_ids = inputs["input_ids"].to(device)
        output = model.generate(input_ids=input_ids, attention_mask=inputs["attention_mask"].to(device),
                                max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=NUM_BEAMS)
        return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()

    return model, generate


# ---------------------------------------------------------------------------------------------------------------- panta
def panta_user_turn(prompt: str, pictos_path: list[str], prompt_after: bool) -> dict:
    content = [{"type": "text", "text": prompt}, {"type": "pictos", "pictos_path": pictos_path}]
    return {"role": "user", "content": content[::-1] if prompt_after else content}


def panta_messages(sample: dict, shots: list[dict], prompt: str, prompt_after: bool) -> tuple[list[dict], list[str]]:
    """ Returns the messages and all the pictos in order of appearance (the vision features are scattered sequentially
    on the [IMG] tokens) """
    messages, pictos = [], []
    for s in shots:
        messages += [panta_user_turn(prompt, s["pictos_path_input"], prompt_after),
                     {"role": "assistant", "content": [{"type": "text", "text": s["sentence"]}]}]
        pictos += s["pictos_path_input"]
    messages.append(panta_user_turn(prompt, sample["pictos_path_input"], prompt_after))
    return messages, pictos + sample["pictos_path_input"]


def load_panta(checkpoint: str, device: str, processor):
    from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT
    from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import load_model_instruct

    model = load_model_instruct(checkpoint_name=checkpoint, device=device).to(device).eval()
    dtype = next(model.parameters()).dtype
    prompts = {"train": PROMPT_INSTRUCT_PICTO2TEXT, "plain": PROMPT_PLAIN_IMAGES}

    @torch.no_grad()
    def generate(sample: dict, shots: list[dict], config: dict) -> str:
        messages, pictos = panta_messages(sample, shots, prompts[config["prompt"]], config["prompt_after"])
        inputs = processor(text=[processor.apply_chat_template(inputs=messages)[0]], images=[pictos],
                           return_tensors="pt")
        if inputs["input_ids"].shape[1] > processor.model_max_length:
            raise ValueError(f"Prompt too long: {inputs['input_ids'].shape[1]} tokens")
        inputs = {key: value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
                  for key, value in inputs.items() if torch.is_tensor(value)}
        output = model.generate(processor=processor, **inputs, generate_text=True, output_picto=False,
                                output_speech=False, max_length_text=MAX_NEW_TOKENS)
        return processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip()

    return model, generate


def build_panta_processor(device: str):
    from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME
    from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
    from panta_gen.processor.base_processor import PantaProcessor

    return PantaProcessor(audio_tokenizer=BiCodecPantaTokenizer(device=device), text_model_name=TEXT_MODEL_NAME,
                          nb_tokens_per_picto=NB_TOKENS_PER_PICTO)


# ------------------------------------------------------------------------------------------------------------ inference
def run_model(model_name: str, seeds: list[int], shots_list: list[int], device: str, processor=None) -> None:
    pool, test = load_data()
    configs = configs_of(model_name, shots_list)
    todo = [(seed, name) for seed in seeds for name in configs if not result_path(model_name, seed, name).exists()]
    if not todo:
        logging.info(f"{model_name}: all results already exist")
        return
    model, generate = load_mistral(device) if model_name == MISTRAL else load_panta(model_name, device, processor)
    # Same config with the same shots in the same order (0-shot, same first examples) -> same deterministic outputs
    cache = {}
    for seed, name in todo:
        config = configs[name]
        shots = get_shots(pool, seed, config["k"])
        key = (name, tuple(s["id"] for s in shots))
        if key not in cache:
            cache[key] = [generate(sample, shots, config) for sample in test]
        score_and_save(result_path(model_name, seed, name), model_name,
                       {**config, "seed": seed, "shots": [s["id"] for s in shots]}, test, cache[key])
    del model
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------------------------- report
def load_scores(model_name: str, seed: int, config_name: str) -> list[float] | None:
    path = result_path(model_name, seed, config_name)
    return [json.load(open(path))["scores"][m] for m in METRICS] if path.exists() else None


def mean_vectors(vectors: list[list[float] | None], fn=statistics.mean) -> list[float] | None:
    return None if not vectors or None in vectors else [fn(v[i] for v in vectors) for i in range(len(METRICS))]


def format_table(rows: dict[str, dict[str, list[float] | None]], models: list[str]) -> str:
    col = 30
    lines = ["  config          " + "".join(f"{MODEL_LABELS.get(m, m):<{col}}" for m in models),
             "                  " + "BERTS  BLEU   METEOR WER     " * len(models)]
    for label, by_model in rows.items():
        cells = []
        for m in models:
            values = by_model.get(m)
            cells.append("  ".join(f"{v:.3f}" for v in values) if values else "  -      -      -      -  ")
        lines.append(f"  {label:<16}" + "".join(f"{c:<{col}}" for c in cells))
    return "\n".join(lines)


def config_label(name: str) -> str:
    prompt, k = name.split("_")
    return f"{prompt:<6} {k.replace('shot', ''):>2}-shot"


def write_report(models: list[str], seeds: list[int], shots_list: list[int]) -> str:
    pool, test = load_data()
    names = list(configs_of(PANTA_CHECKPOINTS[0], shots_list))  # train_0shot + plain_<k>shot
    shots_mean = [k for k in shots_list if k >= 1]
    mean_label = f"moyenne {min(shots_mean)}-{max(shots_mean)}" if shots_mean else None

    def add_mean_over_shots(rows: dict) -> dict:
        if mean_label:
            rows[mean_label] = {m: mean_vectors([rows[config_label(f"plain_{k}shot")].get(m) for k in shots_mean])
                                for m in models}
        return rows

    per_seed = {seed: {name: {m: load_scores(m, seed, name) for m in models} for name in names} for seed in seeds}
    out = [
        "Picto -> texte, corpus_medical_v2 : Ministral-3-8B-Instruct (lemmes, prompting) vs Panta (images)",
        f"Test : {len(test)} phrases (référence = src). Pool few-shot : {N_POOL} phrases (split graine {SPLIT_SEED}).",
        "Pour chaque seed, le pool est mélangé avec random.Random(seed) et k-shot = les k premiers exemples.",
        "Métriques : BERTScore, BLEU (corpus), METEOR, WER (corpus). Beam search 4.",
        "",
        "Exemples du pool few-shot :",
    ]
    out += [f"  {i:>2}  {lemmas_str(s)}  ->  {s['sentence']}" for i, s in enumerate(pool)]
    out.append("")
    for seed in seeds:
        rows = {config_label(n): per_seed[seed][n] for n in names}
        out += [f"SEED {seed} : ordre du pool {seed_order(seed)}", format_table(add_mean_over_shots(rows), models), ""]

    mean_rows, std_rows = {}, {}
    for n in names:
        mean_rows[config_label(n)] = {m: mean_vectors([per_seed[s][n][m] for s in seeds]) for m in models}
        std_rows[config_label(n)] = {m: mean_vectors([per_seed[s][n][m] for s in seeds], statistics.pstdev)
                                     for m in models}
    out += [f"MOYENNE sur les {len(seeds)} seeds {seeds}", format_table(add_mean_over_shots(mean_rows), models), "",
            f"ÉCART-TYPE (population) sur les {len(seeds)} seeds", format_table(std_rows, models), ""]
    report = "\n".join(out)
    REPORT_TXT.write_text(report)
    logging.info(f"Report written to {REPORT_TXT}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[MISTRAL] + PANTA_CHECKPOINTS,
                        help="'mistral' and/or Panta checkpoint names (training/checkpoints/<name>.safetensors)")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--shots", nargs="+", type=int, default=list(range(MAX_SHOTS + 1)))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report_only", action="store_true", help="only (re)write rapport.txt from existing results")
    parser.add_argument("--download_only", action="store_true",
                        help=f"only download {MISTRAL_REPO} in {MISTRAL_PATH} (Jean Zay: on a login node)")
    args = parser.parse_args()
    if args.download_only:
        download_mistral()
        return
    if max(args.shots) > N_POOL:
        raise ValueError(f"At most {N_POOL} shots (size of the few-shot pool)")

    if not args.report_only:
        processor = None
        for model_name in args.models:
            if model_name != MISTRAL and processor is None:
                processor = build_panta_processor(args.device)
            run_model(model_name, args.seeds, args.shots, args.device, processor)
    # The report always includes the 3 models (results of other jobs, "-" when missing)
    models = list(dict.fromkeys([MISTRAL] + PANTA_CHECKPOINTS + args.models))
    print(write_report(models, args.seeds, args.shots))


if __name__ == "__main__":
    main()
