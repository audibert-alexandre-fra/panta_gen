""" Build the final datasets: only the answers judged "correct" by the LLM judge (judge_tmp/) are kept.

For each line kept by the first filtering (process_data_training/select_answers.py):
- the chosen answer is kept if it is judged correct
- otherwise the old answer replaces it if it is judged correct and passes the rules of find_problems
- otherwise the line is removed

Usage (from the root of the repository):
python3 dataset_instruct_judged/build_judged_dataset.py <generated_filtered.jsonl> <questions_json_v3_final_capped.jsonl>
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

CURRENT_PATH = Path(__file__).resolve().parent
JUDGE_PATH = CURRENT_PATH.parent / "judge_tmp"
sys.path.append(str(JUDGE_PATH))
from apply_verdicts import decide, load_jsonl, write_jsonl  # noqa: E402

ACCEPTED = {"correct"}


def build(original: Path, name: str, question_key: str, answer_key: str) -> None:
    samples = load_jsonl(original)
    choices = load_jsonl(JUDGE_PATH / "inputs" / f"{name}_selected_choices.jsonl")
    verdicts = {(row["line"], row["source"]): row for row in load_jsonl(JUDGE_PATH / "outputs" / f"{name}_verdicts.jsonl")}
    assert len(samples) == len(choices), f"{original} does not match the judged file"

    judged, decisions = [], Counter()
    for choice in choices:
        if choice["choice"] == "removed":
            continue
        sample = samples[choice["line"]]
        assert sample[question_key] == choice["question"], f"Question mismatch at line {choice['line']}"
        decision = decide(choice, verdicts, ACCEPTED)
        decisions[decision] += 1
        if decision != "removed":
            source = choice["choice"] if decision == "chosen" else "old"
            judged.append({**sample, answer_key: choice[source]})

    write_jsonl(CURRENT_PATH / f"{name}_judged.jsonl", judged)
    print(f"{name}: {len(judged)} kept, decisions: {decisions.most_common()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("generated_filtered", type=Path)
    parser.add_argument("questions", type=Path)
    args = parser.parse_args()
    build(args.generated_filtered, "generated_filtered", "instruction", "output")
    build(args.questions, "questions_json_v3_final_capped", "question", "reponse")


if __name__ == "__main__":
    main()
