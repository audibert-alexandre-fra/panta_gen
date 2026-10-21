""" Baseline Ministral-3-8B-Instruct-2512 (without Panta training) on the french_instruct test set
(jean_zay_instruct/panta_instruct_test_french_instruct.json), text2textpictospeech task only (text question -> text
answer), in 0 / 2 / 4 / 8-shot.

Few-shot examples: jean_zay_instruct/fewshot_text2text_train.json, 8 question / answer pairs of the text2textpictospeech
train set (decoded from jean_zay_instruct/data_instruct/panta_instruct_text2textpictospeech.parquet), drawn with
random.Random(FEWSHOT_SEED) among the answers WITHOUT rejection (REJECT_PATTERN: "demande à ton médecin", "je ne sais
pas"...) and whose question is not in the test set. k-shot = the first k examples, given as previous user / assistant
turns (same user prompt as the question).

Output: eval_instruct_test/baseline_ministral_3_8b_instruct_text2text_v2_<k>shot/results.jsonl, same format (same keys)
as eval_instruct_test.py. Only the text answer to the text question is generated: generated_text_anwere_picto,
generated_picto_answere_text and generated_picto_answere_picto are null.

Usage (from src/panta_gen/evaluation/):
    python eval_instruct_baseline_ministral_text2text.py --shots 2 --max_examples 5
    python eval_instruct_baseline_ministral_text2text.py --build_fewshot   # rewrite fewshot_text2text_train.json
"""
import argparse
import json
import logging
import random
import re
from pathlib import Path

import torch
from tqdm import tqdm

from panta_gen.data_processing.utils import read_json
from panta_gen.evaluation.eval_instruct_baseline_ministral import load_baseline
from panta_gen.evaluation.eval_instruct_test import MAX_LENGTH_TEXT, OUTPUT_FOLDER, TEST_JSON
from panta_gen.training.utils import get_available_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CURRENT_PATH = Path(__file__).resolve().parent
JEAN_ZAY_INSTRUCT = CURRENT_PATH.parent.parent.parent / "jean_zay_instruct"
TRAIN_PARQUET = JEAN_ZAY_INSTRUCT / "data_instruct" / "panta_instruct_text2textpictospeech.parquet"
FEWSHOT_JSON = JEAN_ZAY_INSTRUCT / "fewshot_text2text_train.json"
TOKENIZER_JSON = CURRENT_PATH.parent / "pre_trained_weights" / "mistralai" / "Ministral-3-8B-Instruct-2512" / "tekken.json"
# v2: form constraints added to PROMPT_TEXT_QUESTION (v1 answers had emojis / markdown in ~80 % of the 0-shot samples)
# and beam search 4 as Panta (v1: greedy). v1 results kept in baseline_ministral_3_8b_instruct_text2text_<k>shot/
BASELINE_NAME = "baseline_ministral_3_8b_instruct_text2text_v2"
SHOTS = [0, 2, 4, 8]
FEWSHOT_SEED = 0
NUM_BEAMS = 4  # same as PantaMultiModal.generate for text

SYSTEM_PROMPT = (
    "Tu es un assistant intégré à un outil de Communication Alternative et Améliorée (CAA). "
    "Tes utilisateurs sont des personnes ayant des difficultés de langage ou de compréhension."
)
PROMPT_TEXT_QUESTION = (
    "Réponds à la question suivante en une seule phrase courte, avec des mots simples. "
    "Écris une phrase complète, sur un ton neutre, sans emoji et sans mise en forme markdown. Question : "
)

# Answers that refuse / redirect to someone else instead of answering (medical questions of the train set)
REJECT_PATTERN = re.compile(
    r"médecin|docteur|pharmacien|professionnel|spécialiste|soignant|infirmi|hôpital|urgence|je ne peux pas|"
    r"je ne sais pas|demande[rz]? à|demande de l'aide|parle[rz]? à|en parler|adulte|ne pas répondre|pas sûr",
    re.IGNORECASE,
)


def build_fewshot() -> None:
    """ Decode the pre-tokenized train set and draw the few-shot examples among the answers without rejection """
    import pyarrow.parquet as pq
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_TEXT_QUESTION

    tokenizer = Tekkenizer.from_file(str(TOKENIZER_JSON))
    train = []
    for row in pq.read_table(TRAIN_PARQUET, columns=["input_ids"]).to_pylist():
        decoded = tokenizer.decode(row["input_ids"], special_token_policy=SpecialTokenPolicy.KEEP)
        match = re.match(r"<s>\[INST\](.*)\[/INST\](.*)</s>$", decoded, re.DOTALL)
        assert match and match.group(1).startswith(PROMPT_ANSWER_TEXT_QUESTION), decoded
        train.append({"text_input": match.group(1)[len(PROMPT_ANSWER_TEXT_QUESTION):], "text_output": match.group(2)})

    test_questions = {sample["text_input"] for sample in read_json(str(TEST_JSON))}
    pool = [sample for sample in train
            if not REJECT_PATTERN.search(sample["text_input"]) and not REJECT_PATTERN.search(sample["text_output"])
            and sample["text_input"] not in test_questions]
    shots = random.Random(FEWSHOT_SEED).sample(pool, max(SHOTS))
    with open(FEWSHOT_JSON, "w") as f:
        json.dump({"seed": FEWSHOT_SEED, "n_train": len(train), "n_pool": len(pool), "shots": shots}, f,
                  ensure_ascii=False, indent=1)
    logging.info(f"{len(train)} train samples, {len(pool)} without rejection, {len(shots)} shots saved in {FEWSHOT_JSON}")


def build_messages(question: str, shots: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in shots:
        messages += [{"role": "user", "content": PROMPT_TEXT_QUESTION + shot["text_input"]},
                     {"role": "assistant", "content": shot["text_output"]}]
    return messages + [{"role": "user", "content": PROMPT_TEXT_QUESTION + question}]


@torch.no_grad()
def generate(model, tokenizer, messages: list[dict], device: torch.device) -> str:
    """ Beam search 4 without sampling, as the text generation of PantaMultiModal.generate (model.py) """
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt", return_dict=True)
    input_ids = inputs["input_ids"].to(device)
    output = model.generate(input_ids=input_ids, attention_mask=inputs["attention_mask"].to(device),
                            max_new_tokens=MAX_LENGTH_TEXT, do_sample=False, num_beams=NUM_BEAMS,
                            num_return_sequences=1)
    return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def main(k: int, max_examples: int | None = None, device: torch.device | None = None) -> Path:
    device = device or get_available_device()
    shots = json.load(open(FEWSHOT_JSON))["shots"][:k]
    model, tokenizer = load_baseline(device)

    dataset = read_json(str(TEST_JSON))
    if max_examples is not None:
        dataset = dataset[:max_examples]
    output_root = OUTPUT_FOLDER / f"{BASELINE_NAME}_{k}shot"
    output_root.mkdir(parents=True, exist_ok=True)

    results_path = output_root / "results.jsonl"
    with open(results_path, "w") as f:
        for sample in tqdm(dataset):
            result = {
                "ground_question_text": sample["text_input"],
                "ground_true_question_picto": sample["pictos_path_input"],
                "ground_true_answere_text": sample["text_output"],
                "ground_true_answere_picto": sample["pictos_path_output"],
                "generated_text_answere_text": generate(model, tokenizer, build_messages(sample["text_input"], shots), device),
                # Not generated: text2textpictospeech text output only
                "generated_text_anwere_picto": None,
                "generated_picto_answere_text": None,
                "generated_picto_answere_picto": None,
            }
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    logging.info(f"{len(dataset)} samples ({k}-shot) saved in {results_path}")
    return results_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Baseline Ministral-3-8B-Instruct-2512, text2text few-shot")
    parser.add_argument("--shots", type=int, choices=SHOTS, default=0)
    parser.add_argument("--max_examples", type=int, default=None, help="Only run on the first N samples")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda...), default: first available")
    parser.add_argument("--build_fewshot", action="store_true", help=f"only (re)build {FEWSHOT_JSON.name}")
    args = parser.parse_args()
    if args.build_fewshot:
        build_fewshot()
    else:
        main(args.shots, args.max_examples, torch.device(args.device) if args.device is not None else None)
