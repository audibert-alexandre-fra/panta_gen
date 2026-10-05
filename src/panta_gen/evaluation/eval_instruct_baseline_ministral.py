""" Baseline for eval_instruct_test.py: answers of the base model Ministral-3-8B-Instruct-2512 (without Panta training)
on the french_instruct test set (jean_zay_instruct/panta_instruct_test_french_instruct.json).

The base model can only produce text (no speech, no pictograms), so the two combo tasks are rephrased as text tasks
in an AAC (Communication Alternative et Améliorée) context:
    - text2textpictospeech: text question -> short and simple text answer
    - picto2textpictospeech: the input pictograms are given as their french ARASAAC lemmas, and the model answers
      twice: with a short and simple text answer (text output of the task), and with a sequence of lemmas (one lemma
      per pictogram, picto output of the task), as an AAC user would

Usage (from src/panta_gen/evaluation/):
    python eval_instruct_baseline_ministral.py --max_examples 5 --device cpu
    python eval_instruct_baseline_ministral.py --panta_checkpoint instruct_full_model_fsdp_step_1000

Outputs in eval_instruct_test/baseline_ministral_3_8b_instruct/results.jsonl: one line per sample with the ground truth
(pictograms also rendered as lemmas), the baseline answers, and, if --panta_checkpoint is given and its results.jsonl
exists, the Panta answers of the same sample (generated pictograms rendered as lemmas) for a side by side comparison.
"""
import argparse
import json
import logging
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration
from transformers.tokenization_mistral_common import MistralCommonBackend

from panta_gen.data_processing.utils import read_json
from panta_gen.evaluation.eval_instruct_test import MAX_LENGTH_TEXT, OUTPUT_FOLDER, TEST_JSON
from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import TEXT_MODEL_NAME
from panta_gen.training.utils import get_available_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CURRENT_PATH = Path(__file__).resolve().parent
# Downloaded with pre_trained_weights/download_ministral.py (compute nodes have no internet)
MODEL_PATH = CURRENT_PATH.parent / "pre_trained_weights" / TEXT_MODEL_NAME
# ARASAAC french lexicon: several entries per pictogram (synonyms, plurals...), the first one is the lemma
LEXICON_JSON = CURRENT_PATH.parent.parent.parent / "process_data_training" / "arasaac-lexicon-multi.json"
BASELINE_NAME = "baseline_ministral_3_8b_instruct"
LEMMA_SEPARATOR = " | "

SYSTEM_PROMPT_AAC = (
    "Tu es un assistant intégré à un outil de Communication Alternative et Améliorée (CAA). "
    "Tes utilisateurs sont des personnes ayant des difficultés de langage ou de compréhension "
    "(handicap, troubles du langage, aphasie, enfants, personnes qui apprennent le français). "
    "Chaque réponse sera ensuite lue par une synthèse vocale et traduite en pictogrammes ARASAAC, "
    "elle doit donc être facile à comprendre et facile à représenter en pictogrammes."
)

PROMPT_TEXT_QUESTION_AAC = (
    "Réponds à la question suivante en une seule phrase courte (15 mots maximum), avec des mots simples "
    "et courants, sans mise en forme markdown, sans liste et sans retour à la ligne. "
    "Question : "
)

PROMPT_PICTO_QUESTION_TEXT_AAC = (
    "La question suivante a été écrite en pictogrammes. Chaque pictogramme est représenté par son lemme en français, "
    f"les lemmes sont séparés par \"{LEMMA_SEPARATOR.strip()}\". Le pictogramme \"question\" indique que c'est une question.\n"
    "Réponds à cette question en une seule phrase courte (15 mots maximum), en français correct, avec des mots simples "
    "et courants, sans mise en forme markdown, sans liste et sans retour à la ligne.\n"
    "Question : "
)

PROMPT_PICTO_QUESTION_AAC = (
    "La question suivante a été écrite en pictogrammes. Chaque pictogramme est représenté par son lemme en français, "
    f"les lemmes sont séparés par \"{LEMMA_SEPARATOR.strip()}\". Le pictogramme \"question\" indique que c'est une question.\n"
    "Réponds comme le ferait une personne qui communique en pictogrammes : une réponse courte (4 à 10 pictogrammes), "
    "écrite uniquement comme une suite de lemmes séparés par \""
    f"{LEMMA_SEPARATOR.strip()}\". Un lemme est un mot (ou une expression figée) sous sa forme de base : "
    "verbes à l'infinitif, noms et adjectifs au masculin singulier, pas d'article, pas de conjugaison, pas de "
    "ponctuation. N'écris rien d'autre que la suite de lemmes.\n"
    f"Exemple :\nQuestion : quel{LEMMA_SEPARATOR}chat{LEMMA_SEPARATOR}manger{LEMMA_SEPARATOR}question\n"
    f"Réponse : chat{LEMMA_SEPARATOR}manger{LEMMA_SEPARATOR}croquettes{LEMMA_SEPARATOR}et{LEMMA_SEPARATOR}poisson\n\n"
    "Question : "
)


def load_lemmas() -> dict[str, str]:
    """ Map '1234.png' -> french lemma """
    lemmas = {}
    for entry in read_json(str(LEXICON_JSON)):
        lemmas.setdefault(entry["pictos_path_input"][0], entry["text_output"])
    return lemmas


def to_lemmas(pictos_path: list[str], lemmas: dict[str, str]) -> list[str]:
    """ Unknown pictograms are kept as their file name """
    return [lemmas.get(picto, picto) for picto in pictos_path]


def load_baseline(device: torch.device) -> tuple[Mistral3ForConditionalGeneration, MistralCommonBackend]:
    """ Load the FP8 checkpoint dequantized in bfloat16 (same as PantaTextGenerator.init_from_pretrained) """
    tokenizer = MistralCommonBackend.from_pretrained(str(MODEL_PATH), local_files_only=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
        quantization_config=FineGrainedFP8Config(dequantize=True),
        dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate(
        model: Mistral3ForConditionalGeneration,
        tokenizer: MistralCommonBackend,
        user_prompt: str,
        device: torch.device
    ) -> str:
    """ Greedy answer of the baseline to one prompt """
    inputs = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT_AAC},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = inputs["input_ids"].to(device)
    output = model.generate(
        input_ids=input_ids,
        attention_mask=inputs["attention_mask"].to(device),
        max_new_tokens=MAX_LENGTH_TEXT,
        do_sample=False,
    )
    return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def load_panta_results(checkpoint_name: str | None) -> list[dict] | None:
    """ results.jsonl of eval_instruct_test.py for this checkpoint, if it exists """
    if checkpoint_name is None:
        return None
    results_path = OUTPUT_FOLDER / checkpoint_name / "results.jsonl"
    if not results_path.exists():
        logging.warning(f"{results_path} not found, no Panta answers in the comparison")
        return None
    with open(results_path) as f:
        return [json.loads(line) for line in f]


def main(max_examples: int | None = None, device: torch.device | None = None, panta_checkpoint: str | None = None) -> Path:
    """ Run the baseline on both rephrased combo tasks and return the path of results.jsonl """
    device = device if device is not None else get_available_device()
    logging.info(f"Loading {MODEL_PATH} on {device}")
    model, tokenizer = load_baseline(device)
    lemmas = load_lemmas()
    panta_results = load_panta_results(panta_checkpoint)

    dataset = read_json(str(TEST_JSON))
    if max_examples is not None:
        dataset = dataset[:max_examples]
    output_root = OUTPUT_FOLDER / BASELINE_NAME
    os.makedirs(output_root, exist_ok=True)

    results = []
    for index, sample in enumerate(tqdm(dataset)):
        question_lemmas = to_lemmas(sample["pictos_path_input"], lemmas)
        answer_text = generate(model, tokenizer, PROMPT_TEXT_QUESTION_AAC + sample["text_input"], device)
        answer_picto_text = generate(model, tokenizer, PROMPT_PICTO_QUESTION_TEXT_AAC + LEMMA_SEPARATOR.join(question_lemmas), device)
        answer_picto = generate(model, tokenizer, PROMPT_PICTO_QUESTION_AAC + LEMMA_SEPARATOR.join(question_lemmas), device)
        result = {
            "ground_question_text": sample["text_input"],
            "ground_true_question_picto": sample["pictos_path_input"],
            "ground_true_question_lemmas": question_lemmas,
            "ground_true_answere_text": sample["text_output"],
            "ground_true_answere_picto": sample["pictos_path_output"],
            "ground_true_answere_lemmas": to_lemmas(sample["pictos_path_output"], lemmas),
            "baseline_text_answere_text": answer_text,
            "baseline_picto_answere_text": answer_picto_text,
            "baseline_picto_answere_lemmas": [lemma.strip() for lemma in answer_picto.split(LEMMA_SEPARATOR.strip()) if lemma.strip()],
            "baseline_picto_answere_raw": answer_picto,
        }
        if panta_results is not None and index < len(panta_results):
            panta = panta_results[index]
            assert panta["ground_question_text"] == sample["text_input"], "Panta results are not aligned with the test set"
            result.update({
                "panta_text_answere_text": panta["generated_text_answere_text"],
                "panta_text_answere_lemmas": to_lemmas(panta["generated_text_anwere_picto"], lemmas),
                "panta_picto_answere_text": panta["generated_picto_answere_text"],
                "panta_picto_answere_lemmas": to_lemmas(panta["generated_picto_answere_picto"], lemmas),
            })
        results.append(result)

    results_path = output_root / "results.jsonl"
    with open(results_path, "w") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    logging.info(f"{len(results)} samples saved in {results_path}")
    return results_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Baseline Ministral-3-8B-Instruct-2512 on the french_instruct test set (AAC prompts)")
    parser.add_argument("--max_examples", type=int, default=None, help="Only run on the first N samples")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda...), default: first available")
    parser.add_argument("--panta_checkpoint", type=str, default=None,
                        help="Checkpoint whose eval_instruct_test results.jsonl is added to the comparison")
    args = parser.parse_args()
    main(
        max_examples=args.max_examples,
        device=torch.device(args.device) if args.device is not None else None,
        panta_checkpoint=args.panta_checkpoint,
    )
