""" Build a smaller and more varied picto2text instruct dataset, with multi-turn conversations.

The pre-tokenized picto2text parquets of jean_zay_ptt/data already hold one conversation per row, with the instruct
chat template (PictoToTextCollatePreTokenize, prompt BEFORE the pictos as in training):
    [BOS] [INST] PROMPT_INSTRUCT_PICTO2TEXT [IMG]*4n [IMG_END] [/INST] sentence [EOS]
labels = -100 on [BOS] + the user turn, the sentence + [EOS] otherwise.

A multi-turn conversation is the same template with several turns, so it is built directly at the token level, without
re-tokenizing: [BOS] + each turn without its [BOS]; the labels are concatenated the same way (loss on every assistant
turn), and the pictos of all the turns are concatenated in order (the vision features are scattered sequentially on
the [IMG] tokens, see CollatePreTokenizeInstructFunction).

For each source, rows with at most --max_pictos pictos and whose pictos sequence is not in an evaluation corpus are
sampled without replacement (every pair is used at most once); a --multiturn_ratio of the rows are conversations of
--min_turns to --max_turns turns taken from the same source. The rows of all the sources are shuffled together (the
validation split of the training takes the last rows).

Usage (from jean_zay_instruct/, CPU only, needs pyarrow):
    python build_picto2text_multiturn.py
    python build_picto2text_multiturn.py --rows_per_source 10000 --multiturn_ratio 0.3
"""
import argparse
import glob
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CURRENT_PATH = Path(__file__).resolve().parent
PTT_DATA = CURRENT_PATH.parent / "jean_zay_ptt" / "data"
EVAL_FOLDER = CURRENT_PATH.parent / "src" / "panta_gen" / "evaluation"
EVAL_CORPORA = [EVAL_FOLDER / "picto2text_system1" / "corpus_medical_v2.json",
                EVAL_FOLDER / "picto2text_system2" / "corpus_email_v1.json"]
SOURCES = {
    "wikihow": "wikihow_annotated_chunk_block*picto_final_processed_picto2text.parquet",
    "gutenberg": "gute_annotated_chunkpicto_final_processed_picto2text.parquet",
    "propicto": "propicto-commonvoice_processed_picto2text.parquet",
    "cosmopedia": "cosmo_annotated_chunk_block*picto_final_processed_picto2text.parquet",
}
BOS, INST, INST_END, IMG, IMG_END, EOS = 1, 3, 4, 10, 13, 2
NB_TOKENS_PER_PICTO = 4
ROW_GROUP_SIZE = 1000  # ParquetPantaDataset reads a whole row group for each sample: keep them small


def check_row(row: dict) -> None:
    """ Sanity check of the single-turn structure the concatenation relies on """
    ids, labels, pictos = row["input_ids"], row["labels"], row["pictos_path_input"]
    assert len(pictos) == 1, "one pictos list per row"
    assert ids[0] == BOS and ids[1] == INST and ids[-1] == EOS, "unexpected template"
    assert ids.count(INST) == 1 and ids.count(INST_END) == 1 and ids.count(IMG_END) == 1, "not a single turn"
    assert ids.count(IMG) == NB_TOKENS_PER_PICTO * len(pictos[0]), "[IMG] count != pictos"
    end_user = ids.index(INST_END)
    assert all(label == -100 for label in labels[:end_user + 1]), "user turn not masked"
    assert labels[end_user + 1:] == ids[end_user + 1:], "assistant turn not in the labels"


def merge_turns(rows: list[dict]) -> dict:
    input_ids, labels, pictos = [BOS], [-100], []
    for row in rows:
        input_ids += row["input_ids"][1:]
        labels += row["labels"][1:]
        pictos += row["pictos_path_input"][0]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels,
            "pictos_path_input": [pictos], "task": "picto2text", "nb_turns": len(rows)}


def eval_sequences() -> set[tuple[str, ...]]:
    return {tuple(f"{p}.png" for p in entry["pictos"]) for path in EVAL_CORPORA for entry in json.load(open(path))}


def sample_source(name: str, pattern: str, args, rng: random.Random, excluded: set) -> list[dict]:
    files = sorted(glob.glob(str(PTT_DATA / pattern)))
    if not files:
        raise FileNotFoundError(f"No parquet for {name}: {PTT_DATA / pattern}")
    # Candidates (file, row) from the pictos column only
    candidates = []
    for file in files:
        for i, pictos in enumerate(pq.read_table(file, columns=["pictos_path_input"]).column(0).to_pylist()):
            if 0 < len(pictos[0]) <= args.max_pictos and tuple(pictos[0]) not in excluded:
                candidates.append((file, i))
    rng.shuffle(candidates)

    # Number of rows such that every pair is used once: single rows + multi-turn rows * mean turns
    mean_turns = (args.min_turns + args.max_turns) / 2
    pairs_per_row = 1 - args.multiturn_ratio + args.multiturn_ratio * mean_turns
    nb_rows = min(args.rows_per_source, int(len(candidates) / pairs_per_row))
    nb_multi = round(nb_rows * args.multiturn_ratio)
    turns = [1] * (nb_rows - nb_multi) + [rng.randint(args.min_turns, args.max_turns) for _ in range(nb_multi)]
    chosen = candidates[:sum(turns)]

    # Read the chosen rows
    by_file = {}
    for file, i in chosen:
        by_file.setdefault(file, []).append(i)
    rows = {}
    for file, indices in by_file.items():
        table = pq.read_table(file, columns=["input_ids", "labels", "pictos_path_input"]).take(indices)
        for i, row in zip(indices, table.to_pylist()):
            check_row(row)
            rows[(file, i)] = row

    out, pos = [], 0
    for nb in turns:
        out.append(merge_turns([rows[key] for key in chosen[pos:pos + nb]]))
        pos += nb
    print(f"{name}: {len(candidates)} candidates, {nb_rows} rows ({nb_multi} multi-turn), {len(chosen)} pairs, "
          f"max {max(len(r['input_ids']) for r in out)} tokens")
    return out


def add_arguments(parser: argparse.ArgumentParser, default_output: str) -> None:
    parser.add_argument("--rows_per_source", type=int, default=10000)
    parser.add_argument("--multiturn_ratio", type=float, default=0.3)
    parser.add_argument("--min_turns", type=int, default=2)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--max_pictos", type=int, default=15, help="max pictos per turn")
    parser.add_argument("--max_tokens", type=int, default=2512, help="model_max_length of the training config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=default_output)


def build_rows(args) -> list[dict]:
    """ Sampled and shuffled rows (deterministic for a given seed and arguments) """
    rng = random.Random(args.seed)
    excluded = eval_sequences()
    rows = []
    for name, pattern in SOURCES.items():
        rows += [{**row, "source": name} for row in sample_source(name, pattern, args, rng, excluded)]
    rng.shuffle(rows)
    return rows


def write_rows(rows: list[dict], output: str, max_tokens: int) -> None:
    too_long = [r for r in rows if len(r["input_ids"]) > max_tokens]
    assert not too_long, f"{len(too_long)} rows longer than {max_tokens} tokens"
    # Same columns as the other pre-tokenized picto2text parquets (source / nb_turns kept apart for the stats)
    columns = ["input_ids", "attention_mask", "labels", "pictos_path_input", "task"]
    pq.write_table(pa.Table.from_pylist([{c: r[c] for c in columns} for r in rows]), output,
                   row_group_size=ROW_GROUP_SIZE)
    stats = {}
    for r in rows:
        stats.setdefault(r["source"], [0, 0, 0])
        stats[r["source"]][0] += 1
        stats[r["source"]][1] += r["nb_turns"] > 1
        stats[r["source"]][2] += r["nb_turns"]
    print(f"\n{len(rows)} rows ({sum(s[1] for s in stats.values())} multi-turn, {sum(s[2] for s in stats.values())} "
          f"pairs) written to {output}")
    for name, (nb, multi, pairs) in stats.items():
        print(f"  {name:<11} {nb:>6} rows  {multi:>5} multi-turn  {pairs:>6} pairs")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser, str(CURRENT_PATH / "data_instruct" / "panta_instruct_picto2text_multiturn.parquet"))
    args = parser.parse_args()
    rows = build_rows(args)
    write_rows(rows, args.output, args.max_tokens)


if __name__ == "__main__":
    main()
