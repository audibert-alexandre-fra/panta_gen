""" Build process_data_training/arasaac-lexicon-multi.json (french ARASAAC lexicon: pictogram -> lemma) used by
src/panta_gen/evaluation/eval_instruct_baseline_ministral.py.

Same entries as the json saved by process_dataset_benoit.py, without loading the processor (no GPU / BiCodec needed).
Needs access to Hugging Face (blocked on the Jean Zay login nodes, OK on prepost), from jean_zay_instruct/:
    sbatch build_arasaac_lexicon.slurm
"""
from pathlib import Path

from datasets import load_dataset

from panta_gen.data_processing.utils import save_json

NAME_DATASET = "benoitfavre/arasaac-lexicon-multi"
THRESHOLD_SCORE = 0.6
OUTPUT_JSON = Path(__file__).resolve().parent / Path(NAME_DATASET).name


def process_picto(picto: str | int | float) -> str:
    if isinstance(picto, str):
        return picto if picto.endswith(".png") else picto + ".png"
    if isinstance(picto, (int, float)):
        return str(int(picto)) + ".png"
    raise ValueError(f"Unknown picto type: {type(picto)}")


def main() -> None:
    all_outputs = []
    for sample in load_dataset(NAME_DATASET)["train"]:
        if sample.get("lang", "fra_Latn") != "fra_Latn":
            continue
        score = sample.get("score", 1)
        if score is not None and score > THRESHOLD_SCORE:
            all_outputs.append({
                "text_output": sample["text"],
                "pictos_path_input": [process_picto(picto) for picto in sample["pictos"] if picto != ""],
            })
    print(f"{len(all_outputs)} entries")
    save_json(path=str(OUTPUT_JSON), data=all_outputs)


if __name__ == '__main__':
    main()
