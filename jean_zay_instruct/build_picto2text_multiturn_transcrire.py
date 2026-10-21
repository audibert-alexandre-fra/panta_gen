""" Same picto2text multi-turn dataset as build_picto2text_multiturn.py, with PROMPT_INSTRUCT_PICTO2TEXT_TRANSCRIBE in
place of PROMPT_INSTRUCT_PICTO2TEXT.

The rows are sampled exactly as build_picto2text_multiturn.py (same arguments, same seed -> same pictos, sentences,
turns and order), then in every user turn the tokens of the old prompt (between [INST] and the first [IMG]) are
replaced by the tokens of the new prompt; the labels of the user turn stay -100. So the only difference with
panta_instruct_picto2text_multiturn.parquet is the prompt: controlled experiment on the prompt.

The prompts are tokenized with the tokenizer of the processor (pre_trained_weights/<text model>/tekken.json); the old
prompt tokens must be found in every turn of the data, otherwise the script stops.

Usage (from jean_zay_instruct/, CPU only): see build_picto2text_multiturn_transcrire.slurm
    uv run --no-sync python build_picto2text_multiturn_transcrire.py
"""
import argparse
from pathlib import Path

from transformers.tokenization_mistral_common import MistralCommonBackend

from build_picto2text_multiturn import IMG, INST, add_arguments, build_rows, write_rows
from panta_gen.data_processing.prompt_instruct import (PROMPT_INSTRUCT_PICTO2TEXT,
                                                       PROMPT_INSTRUCT_PICTO2TEXT_TRANSCRIBE)

CURRENT_PATH = Path(__file__).resolve().parent
TEXT_MODEL_PATH = CURRENT_PATH.parent / "src" / "panta_gen" / "pre_trained_weights" / "mistralai" / "Ministral-3-8B-Instruct-2512"


def tokenize_prompt(tokenizer, prompt: str) -> list[int]:
    """ Tokens of a prompt alone, as in the chat template between [INST] and the pictos (without the BOS) """
    ids = tokenizer([prompt])["input_ids"][0]
    return ids[1:] if ids[0] == tokenizer.bos_token_id else ids


def replace_prompt(row: dict, old: list[int], new: list[int]) -> dict:
    """ Replace the prompt of every user turn ([INST] old [IMG]... -> [INST] new [IMG]...) """
    ids, labels = row["input_ids"], row["labels"]
    out_ids, out_labels, i, nb_replaced = [], [], 0, 0
    while i < len(ids):
        out_ids.append(ids[i])
        out_labels.append(labels[i])
        if ids[i] == INST:
            prompt = ids[i + 1:i + 1 + len(old)]
            assert prompt == old and ids[i + 1 + len(old)] == IMG, "old prompt not found after [INST]"
            assert all(label == -100 for label in labels[i + 1:i + 1 + len(old)]), "prompt in the labels"
            out_ids += new
            out_labels += [-100] * len(new)
            i += 1 + len(old)
            nb_replaced += 1
        else:
            i += 1
    assert nb_replaced == row["nb_turns"] == ids.count(INST), "every turn must have its prompt replaced"
    return {**row, "input_ids": out_ids, "labels": out_labels, "attention_mask": [1] * len(out_ids)}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_arguments(parser, str(CURRENT_PATH / "data_instruct" / "panta_instruct_picto2text_multiturn_transcrire.parquet"))
    args = parser.parse_args()

    tokenizer = MistralCommonBackend.from_pretrained(str(TEXT_MODEL_PATH), local_files_only=True)
    old = tokenize_prompt(tokenizer, PROMPT_INSTRUCT_PICTO2TEXT)
    new = tokenize_prompt(tokenizer, PROMPT_INSTRUCT_PICTO2TEXT_TRANSCRIBE)
    print(f"old prompt {PROMPT_INSTRUCT_PICTO2TEXT!r}: {old}")
    print(f"new prompt {PROMPT_INSTRUCT_PICTO2TEXT_TRANSCRIBE!r}: {new}")

    rows = [replace_prompt(row, old, new) for row in build_rows(args)]
    write_rows(rows, args.output, args.max_tokens)


if __name__ == "__main__":
    main()
