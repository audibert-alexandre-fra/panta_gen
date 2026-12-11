""" Prepare the test set of audibeal74/instruct_v2_multi_modal for eval_panta.py / eval_ministral.py (CPU, run once).

Inputs (downloaded from Hugging Face on a machine with internet, the Jean Zay nodes have none):
    data/test-00000-of-00001.parquet   test split (711 rows, french_instruct)
    data/fewshot_pool_train.json       540 rows of the train split (20 every 1000 rows, text fields only, datasets-server API)
Outputs:
    data/test.json            one record per row: index, text_input, text_output, pictos_path_input, pictos_path_output,
                              speech_path_input (data/audio_input/<index>.wav), source
    data/audio_input/*.wav    question audio of each test row (24 kHz, as in the dataset)
    data/fewshot_8.json       the 8 few-shot examples of eval_ministral.py (seed 0, questions absent from the test set)
    data/lemmas_fr.json       picto file name -> french ARASAAC lemma, rebuilt from the picto2text lexicon parquet
                              (jean_zay_ptt/data/arasaac_lexicon_picto2text.parquet: first entry of each single picto,
                              the same rule as eval_instruct_baseline_ministral.load_lemmas on the old json lexicon)

Usage (from src/panta_gen/evaluation/eval_instruct_v2/): python prepare.py
"""
import json
import random
from pathlib import Path

import pandas as pd

from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parents[3]
LEXICON_PARQUET = ROOT / "jean_zay_ptt" / "data" / "arasaac_lexicon_picto2text.parquet"
NB_SHOTS = 8


def to_picto_path(pictos) -> list[str]:
    return [str(p) if str(p).endswith(".png") else f"{p}.png" for p in pictos]


def main() -> None:
    test = pd.read_parquet(DATA / "test-00000-of-00001.parquet")
    (DATA / "audio_input").mkdir(exist_ok=True)
    records = []
    for index, row in enumerate(test.itertuples()):
        audio_path = DATA / "audio_input" / f"{index:05d}.wav"
        audio_path.write_bytes(row.audio_input["bytes"])
        records.append({"index": index, "text_input": row.text_input, "text_output": row.text_output,
                        "pictos_path_input": to_picto_path(row.pictos_input), "pictos_path_output": to_picto_path(row.pictos_output),
                        "speech_path_input": str(audio_path), "source": row.source})
    (DATA / "test.json").write_text(json.dumps(records, ensure_ascii=False, indent=1))
    print(f"test.json: {len(records)} rows, {len(records)} wav")

    processor = PantaProcessor(audio_tokenizer=BiCodecPantaTokenizer(device="cpu"), text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
                               speech_model_str="openai/whisper-large-v3", compress_audio_ration=4)
    lexicon = pd.read_parquet(LEXICON_PARQUET, columns=["labels", "pictos_path_input"])
    lemmas = {}
    for labels, pictos in zip(lexicon["labels"], lexicon["pictos_path_input"]):
        # pictos_path_input is one list of pictos per image group: [['2244.png']] for a single picto
        flat = [str(p) for group in pictos for p in group]
        if len(flat) != 1 or flat[0] in lemmas:
            continue
        tokens = [int(t) for t in labels if t != -100]
        lemmas[flat[0]] = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    (DATA / "lemmas_fr.json").write_text(json.dumps(lemmas, ensure_ascii=False, indent=0))
    needed = {p for r in records for p in r["pictos_path_input"]}
    print(f"lemmas_fr.json: {len(lemmas)} pictos, {len(needed - set(lemmas))} / {len(needed)} pictos of the test questions without lemma")

    test_questions = {r["text_input"].strip().lower() for r in records}
    pool = [r for r in json.loads((DATA / "fewshot_pool_train.json").read_text())
            if r["text_input"].strip().lower() not in test_questions and all(f"{p}.png" in lemmas for p in r["pictos_input"])]
    shots = random.Random(0).sample(pool, NB_SHOTS)
    shots = [{"train_index": s["train_index"], "source": s["source"], "text_input": s["text_input"], "text_output": s["text_output"],
              "pictos_path_input": to_picto_path(s["pictos_input"])} for s in shots]
    (DATA / "fewshot_8.json").write_text(json.dumps(shots, ensure_ascii=False, indent=1))
    for s in shots:
        print(f"  shot [{s['source']}] {s['text_input']} -> {s['text_output']} | {' | '.join(lemmas[p] for p in s['pictos_path_input'])}")


if __name__ == "__main__":
    main()
