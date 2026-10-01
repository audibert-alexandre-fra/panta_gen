""" Build train/dev/test splits for picto -> text transcription from ranking_with_scores.json.

Only sentences where system 1 (human translation) is ranked first or second by the annotators (score_moyen, ties
counted in favour of system 1) are kept, all origins (email, maya, book, medical), with the system 1 pictogram
translation as input. The split is stratified by origin.

Usage (from src/panta_gen/evaluation/):
    python picto2text_system1/split_dataset.py

Outputs in picto2text_system1/: train.json, dev.json, test.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from panta_gen.evaluation.eval_instruct_baseline_ministral import load_lemmas, to_lemmas
from panta_gen.evaluation.eval_instruct_test import to_picto_path

CURRENT_PATH = Path(__file__).resolve().parent
RANKING_JSON = CURRENT_PATH.parent / "ranking_with_scores.json"
SYSTEM_ID = 1
MAX_RANK = 2
SEED = 42
RATIOS = {"train": 10 / 63, "dev": 15 / 63}  # test: everything else (largest split)


def rank_of(scores: dict[int, float], system_id: int) -> int:
    """ 1 + number of systems strictly better """
    return 1 + sum(score > scores[system_id] for score in scores.values())


def main() -> None:
    lemmas = load_lemmas()
    by_origin = defaultdict(list)
    for sample in json.load(open(RANKING_JSON)):
        scores = {t["system_id"]: t["score_moyen"] for t in sample["translations"]}
        rank = rank_of(scores, SYSTEM_ID)
        if rank > MAX_RANK:
            continue
        pictos = to_picto_path(next(t["picto_translation"] for t in sample["translations"] if t["system_id"] == SYSTEM_ID))
        by_origin[sample["origin"]].append({
            "sentence": sample["sentence"],
            "origin": sample["origin"],
            "pictos_path_input": pictos,
            "lemmas": to_lemmas(pictos, lemmas),
            "rank_system_1": rank,
            "score_moyen": scores[SYSTEM_ID],
            "kendall_w": sample["kendall_w"],
        })

    # Stratified split: per origin, shuffle and cut with the same ratios
    rng = random.Random(SEED)
    splits = {"train": [], "dev": [], "test": []}
    for origin in sorted(by_origin):
        samples = by_origin[origin]
        rng.shuffle(samples)
        n_train = round(len(samples) * RATIOS["train"])
        n_dev = round(len(samples) * RATIOS["dev"])
        splits["train"] += samples[:n_train]
        splits["dev"] += samples[n_train:n_train + n_dev]
        splits["test"] += samples[n_train + n_dev:]

    for name, samples in splits.items():
        with open(CURRENT_PATH / f"{name}.json", "w") as f:
            json.dump(samples, f, ensure_ascii=False, indent=1)
        print(name, len(samples), {origin: sum(s["origin"] == origin for s in samples) for origin in sorted(by_origin)})


if __name__ == "__main__":
    main()
