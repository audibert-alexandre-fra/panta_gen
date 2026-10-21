"""Diverse picto2text training subset: N samples per source corpus (blocks of a corpus merged), no simple lemmas.

Excluded: arasaac-lexicon-multi (one picto -> one lemma) and every sample with a single picto.
Duplicated text_output are removed. Writes picto2text_diverse/<corpus>.json, used by config_data_diverse.yaml.

Usage: python sample_picto2text_diverse.py [--per-corpus 8000] [--seed 42]   # 5 corpora x 8000 = 40k samples
"""
import argparse
import json
import random
from pathlib import Path

current_path = Path(__file__).resolve().parent
SOURCE_DIR = current_path / "picto2text_processed"
OUTPUT_DIR = current_path / "picto2text_diverse"
CORPORA = {
    "cosmo": ["cosmo_annotated_chunk_block0picto_final_processed.json", "cosmo_annotated_chunk_block1picto_final_processed.json"],
    "gute": ["gute_annotated_chunkpicto_final_processed.json"],
    "propicto_commonvoice": ["propicto-commonvoice_processed.json"],
    "viki": ["viki_annotated_chunkpicto_final_processed.json"],
    "wikihow": [f"wikihow_annotated_chunk_block{k}picto_final_processed.json" for k in range(7)],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-corpus", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    for corpus, files in CORPORA.items():
        samples = [s for f in files for s in json.load(open(SOURCE_DIR / f))]
        seen, candidates = set(), []
        for s in samples:
            if len(s["pictos_path_input"]) > 1 and s["text_output"] not in seen:
                seen.add(s["text_output"])
                candidates.append(s)
        selected = random.Random(args.seed).sample(candidates, min(args.per_corpus, len(candidates)))
        json.dump(selected, open(OUTPUT_DIR / f"{corpus}.json", "w"), ensure_ascii=False, indent=1)
        print(f"{corpus}: {len(samples)} samples, {len(candidates)} candidates, {len(selected)} selected", flush=True)


if __name__ == "__main__":
    main()
