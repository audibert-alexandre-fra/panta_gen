""" Picto -> text few-shot evaluation: Ministral-3-8B-Instruct (prompting) vs Panta checkpoints, 0 to 10 shots,
averaged over several seeds, on one of the CORPORA (--corpus):
  - medical : picto2text_system1/corpus_medical_v2.json (250 sentences, caregiver -> patient)
  - email   : picto2text_system2/corpus_email_v1.json (140 personal emails, translated WAI-NOT style)

Data: reference = "src", input = "pictos" ARASAAC ids. Entries without pictos or with more than max_pictos pictos (out
of the use case and of the training distribution) are dropped. A fixed split (SPLIT_SEED) puts N_POOL sentences aside
as the few-shot pool, the rest is the test set (the same for every seed and model). For a seed s, the pool is
shuffled with random.Random(s) and k-shot = the first k examples of that order, so the seeds change which examples
are chosen and in which order; the orders are the same for every model.

Models:
  - mistral : Ministral-3-8B-Instruct-2512 without training, pictos given as their french ARASAAC lemmas joined by " | ",
              [plain] system prompt, few-shot = previous user / assistant turns.
  - Panta checkpoints : pictos given as images, [plain] prompt repeated in each user turn, after the pictos when k >= 1
              and before them in 0-shot. [train] = the training prompt PROMPT_INSTRUCT_PICTO2TEXT before the pictos in
              every turn (exactly the training format), and [before] = [plain] prompt kept before the pictos in every
              turn for k >= 1. --prompts restricts the computed configs.
Beam search 4 and 80 new tokens max for everyone, same post-processing (clean_answer).

Outputs (in the folder of the corpus):
  - <model>/seed<s>/<config>.json : config, scores and outputs sentence by sentence (already existing files are skipped,
    so a job can be relaunched after a timeout)
  - rapport.txt : one table per seed, then the mean and std over seeds

Usage (from the repo root):
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py                # all models, 5 seeds
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --models mistral
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --report_only
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --corpus email   # -> picto2text_system2/
    python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --download_only  # Ministral in pre_trained_weights
"""
import argparse
import gc
import json
import logging
import os
import random
import re
import statistics
from pathlib import Path

import torch

CURRENT_PATH = Path(__file__).resolve().parent
CORPORA = {
    "medical": {"json": CURRENT_PATH / "corpus_medical_v2.json", "max_pictos": None},  # at most 11 pictos
    # 24 / 137 sentences have more than 15 pictos (up to 80) vs 2.8 % of the picto2text training sequences
    "email": {"json": CURRENT_PATH.parent / "picto2text_system2" / "corpus_email_v1.json", "max_pictos": 15},
}
# Set by set_corpus() (medical by default): corpus json, results and report in the folder of the corpus
CORPUS_JSON = OUTPUT_FOLDER = REPORT_TXT = None
MAX_PICTOS = None
CORPUS_NAME = None

MISTRAL = "mistral"
MISTRAL_REPO = "mistralai/Ministral-3-8B-Instruct-2512"
# Local copy of the HF repo (compute nodes of Jean Zay have no internet): filled by --download_only on a login node
MISTRAL_PATH = CURRENT_PATH.parent.parent / "pre_trained_weights" / MISTRAL_REPO
MISTRAL_IGNORE = ["consolidated.safetensors", "params.json"]  # mistral-format duplicate of the HF weights
PANTA_CHECKPOINTS = ["instruct_full_model_fsdp_lr1e6_lrdec1e5", "picto_to_text_ft_instruct_7e6",
                     # same training as lr1e6_lrdec1e5 with the varied multi-turn picto2text data
                     # (jean_zay_instruct/build_picto2text_multiturn.py)
                     "instruct_full_model_fsdp_lr1e6_lrdec1e5_p2t_multiturn",
                     # same data with the explicit transcription prompt (build_picto2text_multiturn_transcrire.py)
                     "instruct_full_model_fsdp_lr1e6_lrdec1e5_p2t_multiturn_transcrire",
                     # picto2text adapter only (LLM frozen), pictos given by id: one <SPECIAL_20> per picto replaced by
                     # a picto id embedding initialized from the french lemmas, best lr of jean_zay_ptt_lemma (final step)
                     "ptt_id_lr5e-3",
                     # picto2text adapter only (LLM frozen), pictos given as images (latent: frozen vision tower +
                     # projector + perceiver pooling), best lr of jean_zay_ptt_latent (final step), same base as ptt_id
                     "ptt_latent_lr5e-5",
                     # reference checkpoint of the latent instruct grid search (full_model, base pantagruel_v2,
                     # jean_zay_instruct/launch_latent_lr1e6_lrdec5e6.slurm)
                     "instruct_latent_lr1e6_lrdec5e6"]
# Base weights (pre_trained_weights/<name>, training_load_init) and picto_input_mode of the checkpoints that differ
# from the default (instruct, latent = pictos given as images)
BASE_WEIGHTS = {"ptt_id_lr5e-3": "instruct_picto", "ptt_latent_lr5e-5": "instruct_picto",
                "instruct_latent_lr1e6_lrdec5e6": "pantagruel_v2"}
PICTO_INPUT_MODE = {"ptt_id_lr5e-3": "id"}
# [train] prompt = the picto2text prompt the checkpoint was trained with (default: PROMPT_INSTRUCT_PICTO2TEXT)
TRAIN_PROMPT_NAME = {
    "instruct_full_model_fsdp_lr1e6_lrdec1e5_p2t_multiturn_transcrire": "PROMPT_INSTRUCT_PICTO2TEXT_TRANSCRIBE",
}
MODEL_LABELS = {
    MISTRAL: "Mistral (lemmes)",
    "instruct_full_model_fsdp_lr1e6_lrdec1e5": "Panta lr1e6_lrdec1e5",
    "picto_to_text_ft_instruct_7e6": "Panta picto_to_text_ft_7e6",
    "instruct_full_model_fsdp_lr1e6_lrdec1e5_p2t_multiturn": "Panta lr1e6 p2t_multiturn",
    "instruct_full_model_fsdp_lr1e6_lrdec1e5_p2t_multiturn_transcrire": "Panta p2t_multi transcrire",
    "ptt_id_lr5e-3": "Panta id lemmes lr5e-3",
    "ptt_latent_lr5e-5": "Panta latent lr5e-5",
    "instruct_latent_lr1e6_lrdec5e6": "Panta instruct latent lr1e6",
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

# Analysis appended at the end of rapport.txt
REPORT_NOTES = {}
# checks done on the 2026-10-01 results
REPORT_NOTES["medical"] = """\
ANALYSE
  Vérifications :
  - Pas de fuite : aucune des 248 séquences de pictos du corpus n'apparaît dans les données d'entraînement picto2text
    de Panta (jean_zay_ptt/data/*.parquet : arasaac-lexicon, cosmo, gutenberg, propicto-commonvoice, viki, wikihow,
    ~1,8 M séquences).
  - Pas de lemme manquant pour Mistral : les 1216 pictos du corpus ont tous un lemme dans arasaac-lexicon-multi.json.

  Équité de la comparaison : globalement équitable.
  - Même corps de prompt, mêmes exemples few-shot dans le même ordre, même décodage, même post-traitement.
  - Le format est le plus naturel pour chaque modèle (prompt system + tours lemmes pour Mistral, prompt dans le tour
    user comme à l'entraînement pour Panta).
  - L'écart Panta > Mistral vient surtout de l'ambiguïté des lemmes : Mistral lit "égal", "manger" (pour prendre un
    médicament), "combien y en a-t-il ?"... et produit par ex. "mangez-vous trois fois plus de médicaments", alors
    que Panta, entraîné sur les images ARASAAC, interprète mieux le sens des pictos.

  Réserves :
  - Position du prompt Panta : AVANT les pictos à l'entraînement et en 0-shot, APRÈS en few-shot. Ce décalage
    défavoriserait plutôt Panta (n'explique pas son avance) ; testé par les lignes [before] (prompt avant les pictos
    en few-shot) à comparer aux lignes [plain].
  - Registre : aucun prompt n'indique qu'un soignant parle au patient. En 0-shot, le picto "tu" donne du tutoiement
    ("as-tu de la fièvre ?") alors que les références vouvoient ("avez-vous de la fièvre ?"). Une bonne partie du gain
    0 -> few-shot vient de l'apprentissage du style (vouvoiement), pas seulement de la lecture des pictos.
  - Casse et ponctuation : sans effet sur les scores, les métriques sont calculées après metrics.normalize
    (minuscules, ponctuation supprimée, tirets remplacés par des espaces).
  - Domaine : corpus 100 % médical, phrases courtes et répétitives, pool few-shot tiré du même corpus (exemples
    in-domain). Les scores ne sont pas comparables à l'ancienne évaluation picto2text_system1_archive
    (ranking_with_scores.json, origines variées, Panta en 0-shot seulement).
  - Écart entre les deux checkpoints Panta (~0,01-0,02) du même ordre que l'écart-type entre seeds : non significatif.
"""

# checks done on the corpus before the evaluation (2026-10-02)
REPORT_NOTES["email"] = """\
NOTES SUR LE CORPUS
  - Registre opposé au corpus médical : ~50 % des références tutoient, 1 % vouvoient, 16 % de questions ; messages
    personnels (salutations, école, famille), probablement des emails WAI-NOT traduits du néerlandais (français parfois
    peu naturel : "je peux Wai-Not", "dois-je jeter une assiette de spaghetti sur le sol").
  - Nettoyage : 3 entrées sans pictos retirées ("S7", "Mar", "s10") et les 24 phrases de plus de 15 pictos (jusqu'à
    80 pictos / 86 mots, souvent plusieurs phrases collées) : hors du cas d'usage (messages courts) et de la
    distribution d'entraînement (moyenne 7,7 pictos, 99 % <= 18, 2,8 % > 15). Reste 113 phrases (19 mots max).
    Un premier lancement avec des exemples few-shot jusqu'à 30 pictos faisait recopier mot pour mot à Panta un
    exemple de 26 pictos dans ses sorties.
  - Pas de fuite : 3 séquences sur 137 (avant filtrage) apparaissent dans les données d'entraînement picto2text de Panta, ce sont des
    pictos isolés du lexique ARASAAC ("où habites-tu ?", "10 heures", "salutations, Peter."), pas des phrases.
  - Pas de lemme manquant pour Mistral : les 1376 pictos du corpus ont tous un lemme dans arasaac-lexicon-multi.json.
  - Noms propres : ~59 phrases sur 140 contiennent un prénom (Annick, Julie, Tim De Bock...) sans picto : impossible à
    générer, pénalise tous les modèles de la même façon (40 phrases sur 113 après filtrage). 17 phrases ont 2 pictos ou moins ("salutations Sven").
  - Corpus petit (103 phrases de test) : écart-type entre seeds attendu plus grand que sur le corpus médical.
"""


def set_corpus(name: str) -> None:
    global CORPUS_NAME, CORPUS_JSON, OUTPUT_FOLDER, REPORT_TXT, MAX_PICTOS
    corpus = CORPORA[name]
    CORPUS_NAME, CORPUS_JSON = name, corpus["json"]
    OUTPUT_FOLDER, REPORT_TXT = CORPUS_JSON.parent / "results", CORPUS_JSON.parent / "rapport.txt"
    MAX_PICTOS = corpus["max_pictos"]


set_corpus("medical")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ----------------------------------------------------------------------------------------------------------------- data
def load_data() -> tuple[list[dict], list[dict]]:
    """ Returns (few-shot pool, test). Each sample: id, sentence (= src), pictos_path_input, lemmas """
    from panta_gen.evaluation.eval_instruct_baseline_ministral import load_lemmas, to_lemmas
    from panta_gen.evaluation.eval_instruct_test import to_picto_path

    lemmas = load_lemmas()
    samples = []
    for entry in json.load(open(CORPUS_JSON)):
        if not entry["pictos"] or (MAX_PICTOS and len(entry["pictos"]) > MAX_PICTOS):
            continue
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


def configs_of(model_name: str, shots_list: list[int], prompts: list[str] | None = None) -> dict[str, dict]:
    """ All the configs of a model, or only those of the given prompts (train / plain / before) """
    configs = {}
    if model_name != MISTRAL:
        # Training prompt PROMPT_INSTRUCT_PICTO2TEXT BEFORE the pictos in every turn: exactly the training format
        # (multi-turn for the p2t_multiturn checkpoint)
        for k in shots_list:
            configs[f"train_{k}shot"] = {"prompt": "train", "k": k, "prompt_after": False}
    for k in shots_list:
        configs[f"plain_{k}shot"] = {"prompt": "plain", "k": k, "prompt_after": k > 0}
    if model_name != MISTRAL:
        # Same [plain] prompt but kept BEFORE the pictos in every turn, as in training (new result files only)
        for k in shots_list:
            if k >= 1:
                configs[f"before_{k}shot"] = {"prompt": "plain", "k": k, "prompt_after": False}
    if prompts:
        configs = {name: config for name, config in configs.items() if name.split("_")[0] in prompts}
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
    # Atomic write (temporary file + rename): parallel jobs on the same model never read a half-written file
    tmp_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp_path, "w") as f:
        json.dump({"model": model_name, "config": config, "scores": scores, "outputs": [
            {"id": s["id"], "lemmas": lemmas_str(s), "ref": r, "hyp": h, "raw": raw}
            for s, r, h, raw in zip(data, refs, hyps, raws)
        ]}, f, ensure_ascii=False, indent=1)
    os.replace(tmp_path, path)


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
    from panta_gen.data_processing import prompt_instruct
    from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import load_model_instruct

    model = load_model_instruct(checkpoint_name=checkpoint, device=device,
                                base_weights=BASE_WEIGHTS.get(checkpoint, "instruct")).to(device).eval()
    model.config.picto_input_mode = processor.picto_input_mode
    dtype = next(model.parameters()).dtype
    train_prompt = getattr(prompt_instruct, TRAIN_PROMPT_NAME.get(checkpoint, "PROMPT_INSTRUCT_PICTO2TEXT"))
    logging.info(f"{checkpoint}: [train] prompt {train_prompt!r}")
    prompts = {"train": train_prompt, "plain": PROMPT_PLAIN_IMAGES}

    @torch.no_grad()
    def generate(sample: dict, shots: list[dict], config: dict) -> str:
        messages, pictos = panta_messages(sample, shots, prompts[config["prompt"]], config["prompt_after"])
        # pictos_input: images in latent mode, picto_ids_input in id mode
        inputs = processor(text=[processor.apply_chat_template(inputs=messages)[0]], pictos_input=[pictos],
                           return_tensors="pt")
        if inputs["input_ids"].shape[1] > processor.model_max_length:
            raise ValueError(f"Prompt too long: {inputs['input_ids'].shape[1]} tokens")
        inputs = {key: value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
                  for key, value in inputs.items() if torch.is_tensor(value)}
        output = model.generate(processor=processor, **inputs, generate_text=True, output_picto=False,
                                output_speech=False, max_length_text=MAX_NEW_TOKENS)
        return processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip()

    return model, generate


def build_panta_processor(device: str, picto_input_mode: str = "latent"):
    from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME
    from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
    from panta_gen.processor.base_processor import PantaProcessor

    return PantaProcessor(audio_tokenizer=BiCodecPantaTokenizer(device=device), text_model_name=TEXT_MODEL_NAME,
                          nb_tokens_per_picto=NB_TOKENS_PER_PICTO, picto_input_mode=picto_input_mode)


# ------------------------------------------------------------------------------------------------------------ inference
def run_model(model_name: str, seeds: list[int], shots_list: list[int], device: str, processor=None,
              prompts: list[str] | None = None) -> None:
    pool, test = load_data()
    configs = configs_of(model_name, shots_list, prompts)
    if prompts is None:
        # Default = the configs computed before the few-shot [train] ones were added: they are only computed with
        # --prompts train, so that relaunching the existing slurm scripts does not compute them
        configs = {name: config for name, config in configs.items() if name.startswith(("train_0shot", "plain_", "before_"))}
    test_ids = [s["id"] for s in test]
    for path in OUTPUT_FOLDER.glob(f"{model_name}/seed*/*.json"):
        try:
            outputs = json.load(open(path))["outputs"]
        except json.JSONDecodeError:
            # Truncated file of a job cancelled while writing (before the atomic writes): computed again below
            logging.warning(f"{path} is unreadable (truncated): deleted, it will be computed again")
            path.unlink(missing_ok=True)
            continue
        if [o["id"] for o in outputs] != test_ids:
            raise RuntimeError(f"{path} was computed on another test split: delete {OUTPUT_FOLDER / model_name}")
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
    names = list(configs_of(PANTA_CHECKPOINTS[0], shots_list))  # train_<k>shot + plain_<k>shot + before_<k>shot
    shots_mean = [k for k in shots_list if k >= 1]
    mean_labels = {"train": f"moy. train {min(shots_mean)}-{max(shots_mean)}",
                   "plain": f"moyenne {min(shots_mean)}-{max(shots_mean)}",
                   "before": f"moy. bef. {min(shots_mean)}-{max(shots_mean)}"} if shots_mean else {}

    def add_mean_over_shots(rows: dict) -> dict:
        for prompt, label in mean_labels.items():
            rows[label] = {m: mean_vectors([rows[config_label(f"{prompt}_{k}shot")].get(m) for k in shots_mean])
                           for m in models}
        return rows

    from panta_gen.data_processing import prompt_instruct
    from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT

    def indent(text: str) -> list[str]:
        return ["    " + line for line in text.split("\n")]

    example = get_shots(pool, seeds[0], 2)  # 2-shot example of the report = the first seed
    per_seed = {seed: {name: {m: load_scores(m, seed, name) for m in models} for name in names} for seed in seeds}
    out = [
        f"Picto -> texte, {CORPUS_JSON.stem} : Ministral-3-8B-Instruct (lemmes, prompting) vs Panta (images)",
        f"Test : {len(test)} phrases (référence = src). Pool few-shot : {N_POOL} phrases (split graine {SPLIT_SEED}).",
        "Pour chaque seed, le pool est mélangé avec random.Random(seed) et k-shot = les k premiers exemples.",
        "Métriques : BERTScore, BLEU (corpus), METEOR, WER (corpus), après normalisation (minuscules, sans ponctuation). "
        f"Beam search {NUM_BEAMS}, {MAX_NEW_TOKENS} tokens max, même post-traitement (clean_answer) pour tous les modèles.",
        "",
        "PROMPTS",
        f"  Mistral ({MISTRAL_REPO}, sans entraînement, FP8 déquantifié en bf16) : config [plain] uniquement.",
        "  Pictos donnés par leur lemme français ARASAAC (premier lemme de arasaac-lexicon-multi.json, tous les pictos",
        "  du corpus en ont un). Prompt donné une seule fois en system, les tours user ne contiennent que les lemmes :",
        *indent(PROMPT_PLAIN_LEMMAS),
        "  Exemple (2-shot) :",
        "    [system]    <prompt>",
        *[f"    [user]      {lemmas_str(s):<28} [assistant] {s['sentence']}" for s in example],
        "    [user]      <lemmes de la phrase test>   [assistant] -> génération",
        "",
        "  Panta : pictos donnés en images (4 tokens [IMG] par picto), pas de prompt system, le prompt est répété dans",
        "  chaque tour user. 0-shot : prompt AVANT les pictos (comme à l'entraînement) ; k >= 1 : prompt APRÈS les pictos.",
        *[f"  Sauf {MODEL_LABELS.get(m, m)} : pictos donnés par id ({PICTO_INPUT_MODE[m]}, un token par picto remplacé "
          "par un embedding initialisé depuis les lemmes), même format de prompt." for m in PICTO_INPUT_MODE if m in models],
        "  [train] = prompt d'entraînement (PROMPT_INSTRUCT_PICTO2TEXT), AVANT les pictos dans chaque tour (format exact de l'entraînement) :",
        *indent(PROMPT_INSTRUCT_PICTO2TEXT),
        *[f"    sauf {MODEL_LABELS.get(m, m)} ({name}) : {getattr(prompt_instruct, name)}"
          for m, name in TRAIN_PROMPT_NAME.items() if m in models],
        "  [plain] = même corps que le prompt Mistral, adapté aux images :",
        *indent(PROMPT_PLAIN_IMAGES),
        "  [before] = même prompt [plain], mais AVANT les pictos dans chaque tour (comme à l'entraînement), k >= 1.",
        "  Exemple [plain] (2-shot) :",
        *[f"    [user]      <pictos ex. {i}> <prompt>      [assistant] {s['sentence']}" for i, s in enumerate(example, 1)],
        "    [user]      <pictos test>  <prompt>      [assistant] -> génération",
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
            f"ÉCART-TYPE (population) sur les {len(seeds)} seeds", format_table(std_rows, models), "", REPORT_NOTES[CORPUS_NAME]]
    report = "\n".join(out)
    tmp_report = REPORT_TXT.with_name(f"{REPORT_TXT.name}.tmp{os.getpid()}")
    tmp_report.write_text(report)
    os.replace(tmp_report, REPORT_TXT)
    logging.info(f"Report written to {REPORT_TXT}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=list(CORPORA), default="medical",
                        help="results and rapport.txt are written in the folder of the corpus json")
    parser.add_argument("--models", nargs="+", default=[MISTRAL] + PANTA_CHECKPOINTS,
                        help="'mistral' and/or Panta checkpoint names (training/checkpoints/<name>.safetensors)")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--shots", nargs="+", type=int, default=list(range(MAX_SHOTS + 1)))
    parser.add_argument("--prompts", nargs="+", choices=["train", "plain", "before"], default=None,
                        help="only compute the configs of these prompts (default: train 0-shot, plain, before, as "
                             "before; the few-shot train configs need --prompts train); the report shows all of them")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report_only", action="store_true", help="only (re)write rapport.txt from existing results")
    parser.add_argument("--download_only", action="store_true",
                        help=f"only download {MISTRAL_REPO} in {MISTRAL_PATH} (Jean Zay: on a login node)")
    args = parser.parse_args()
    set_corpus(args.corpus)
    if args.download_only:
        download_mistral()
        return
    if max(args.shots) > N_POOL:
        raise ValueError(f"At most {N_POOL} shots (size of the few-shot pool)")

    if not args.report_only:
        processors = {}  # one per picto_input_mode
        for model_name in args.models:
            processor = None
            if model_name != MISTRAL:
                mode = PICTO_INPUT_MODE.get(model_name, "latent")
                if mode not in processors:
                    processors[mode] = build_panta_processor(args.device, mode)
                processor = processors[mode]
            run_model(model_name, args.seeds, args.shots, args.device, processor, args.prompts)
    # The report always includes all the models (results of other jobs, "-" when missing)
    models = list(dict.fromkeys([MISTRAL] + PANTA_CHECKPOINTS + args.models))
    print(write_report(models, args.seeds, args.shots))


if __name__ == "__main__":
    main()
