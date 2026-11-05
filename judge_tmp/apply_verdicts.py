""" Build the final datasets from the first filtering and the verdicts of judge.py. To run from the repository clone that
contains the selection files, once outputs/ has been copied back from Jean Zay.

The files of the first filtering are not changed, so its removals and its rules still hold:
- a chosen answer judged correct is kept
- otherwise the old answer replaces it if it is judged correct and passes the rules of find_problems. A new answer is
  never used to replace an old one: it was rejected by the first filtering
- otherwise the line is removed

Two files are written next to the selection files of the repository:
- <original>_selected_judged.jsonl: the final dataset
- <original>_selected_judged_choices.jsonl: for each kept line of the first filtering, the decision and the verdicts

Usage: python3 judge_tmp/apply_verdicts.py [--keep-incertain]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
REPO_ROOT = ROOT.parent
sys.path.append(str(REPO_ROOT / "process_data_training"))
from select_answers import DATASETS, find_problems, load_jsonl, write_jsonl  # noqa: E402


def decide(choice: dict, verdicts: dict[tuple[int, str], dict], accepted: set[str]) -> str:
    """ Answer to keep: "chosen", "old" or "removed" """
    line = choice["line"]
    if verdicts[(line, choice["choice"])]["label"] in accepted:
        return "chosen"
    old_verdict = verdicts.get((line, "old"))
    if choice["choice"] == "new" and old_verdict and old_verdict["label"] in accepted and not find_problems(choice["old"]):
        return "old"
    return "removed"


def apply_verdicts(original: Path, answer_key: str, accepted: set[str]) -> None:
    selected_path = original.with_name(f"{original.stem}_selected.jsonl")
    selected = load_jsonl(selected_path)
    choices = load_jsonl(original.with_name(f"{original.stem}_selected_choices.jsonl"))
    kept_choices = [choice for choice in choices if choice["choice"] != "removed"]
    assert len(kept_choices) == len(selected), f"{selected_path} does not match its choices file"
    rows = load_jsonl(ROOT / "outputs" / f"{original.stem}_verdicts.jsonl")
    verdicts = {(row["line"], row["source"]): row for row in rows}

    judged, decisions = [], []
    for choice, sample in zip(kept_choices, selected):
        decision = decide(choice, verdicts, accepted)
        if decision == "chosen":
            judged.append(sample)
        elif decision == "old":
            judged.append({**sample, answer_key: choice["old"]})
        decisions.append({
            "line": choice["line"], "first_choice": choice["choice"], "decision": decision, "question": choice["question"],
            "old": choice["old"], "new": choice["new"],
            "verdict_chosen": verdicts[(choice["line"], choice["choice"])]["label"],
            "justification_chosen": verdicts[(choice["line"], choice["choice"])]["justification"],
            "verdict_old": verdicts.get((choice["line"], "old"), {}).get("label"),
        })

    judged_path = original.with_name(f"{original.stem}_selected_judged.jsonl")
    write_jsonl(judged_path, judged)
    write_jsonl(original.with_name(f"{original.stem}_selected_judged_choices.jsonl"), decisions)
    print(f"{judged_path}: {len(judged)} kept out of {len(selected)}")
    print(f"  decisions: {Counter(row['decision'] for row in decisions).most_common()}")
    print(f"  verdicts of the chosen answers: {Counter(row['verdict_chosen'] for row in decisions).most_common()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-incertain", action="store_true", help="Accept the answers judged uncertain")
    args = parser.parse_args()
    accepted = {"correct", "incertain"} if args.keep_incertain else {"correct"}
    for dataset in DATASETS:
        apply_verdicts(REPO_ROOT / dataset["original"], dataset["answer_key"], accepted)


if __name__ == "__main__":
    main()
