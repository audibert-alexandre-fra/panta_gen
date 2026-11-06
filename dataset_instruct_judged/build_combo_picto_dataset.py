""" Build the combo dataset (text + pictos in input and output) from the judged datasets.

For each (question, answer) pair of the judged jsonl files, the pictograms of the question and of the answer are
looked up in the parquet produced by the text -> picto translation of all_datasets_flatten.json.
If the question or the answer is missing from the parquet, the pair is skipped.

Usage (from the root of the repository):
python3 dataset_instruct_judged/build_combo_picto_dataset.py \
    all_datasets_flatten_picto_final.parquet dataset_instruct_judged/combo_text_picto.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

CURRENT_PATH = Path(__file__).resolve().parent
DEFAULT_DATASET = "synthetic"
TEST_DATASET = "french_instruct"
# file name -> (question key, answer key, dataset name used when the row has no "dataset" field)
JUDGED_FILES = {
    "french_instruct_answers_audited_v2_jury_kept.jsonl": ("question", "reponse", TEST_DATASET),
    "generated_filtered_judged.jsonl": ("instruction", "output", DEFAULT_DATASET),
    "questions_json_v3_final_capped_judged.jsonl": ("question", "reponse", DEFAULT_DATASET),
}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(parquet: Path, output: Path) -> None:
    df = pd.read_parquet(parquet, columns=["text", "pictos"])
    text_to_pictos = {text: [str(p) for p in pictos] for text, pictos in zip(df["text"], df["pictos"])}

    samples, stats = [], Counter()
    for name, (question_key, answer_key, dataset_name) in JUDGED_FILES.items():
        for row in load_jsonl(CURRENT_PATH / name):
            question, answer = row[question_key], row[answer_key]
            if question not in text_to_pictos or answer not in text_to_pictos:
                stats[f"{name} skipped"] += 1
                continue
            stats[f"{name} kept"] += 1
            samples.append({
                "text_input": question,
                "text_output": answer,
                "pictos_path_input": text_to_pictos[question],
                "pictos_path_output": text_to_pictos[answer],
                "dataset": row.get("dataset", dataset_name),
            })

    # The test questions must not appear in the training part, and each (question, answer) pair is kept once.
    test_questions = {sample["text_input"] for sample in samples if sample["dataset"] == TEST_DATASET}
    seen_pairs, deduplicated = set(), []
    for sample in samples:
        pair = (sample["text_input"], sample["text_output"])
        if pair in seen_pairs:
            stats["duplicate pair removed"] += 1
            continue
        if sample["dataset"] != TEST_DATASET and sample["text_input"] in test_questions:
            stats["test question removed from train"] += 1
            continue
        seen_pairs.add(pair)
        deduplicated.append(sample)
    samples = deduplicated

    with open(output, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"{len(samples)} samples written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.parquet, args.output)
