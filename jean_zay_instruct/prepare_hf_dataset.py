""" Download audibeal74/panta_instruct_multi_modal_v1 from Hugging Face and convert it to the Panta JSON format.

The HF parquet shards embed the audio bytes. We dump every audio to `audio/` (next to this script) and write
a JSON with the keys expected by the instruct collates:
    text_input, text_output, pictos_path_input, pictos_path_output, speech_path

Warning: despite the HF README, `audio` is the spoken version of `text_output` (the answer), which is what the
combo collates (TEXT2TEXTPICTOSPEECH / PICTO2TEXTPICTOSPEECH) expect as speech output.

The `french_instruct` source is kept out of the training JSON: it is the final test set. It is written in a separate
JSON so that it is never mixed with the training data.
"""
import argparse
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from tqdm import tqdm

from panta_gen.data_processing.utils import save_json


REPO_ID = "audibeal74/panta_instruct_multi_modal_v1"
TEST_SOURCES = ("french_instruct",)  # Final test set, never used for training
COLUMNS = ["audio", "text_input", "text_output", "pictos_input", "pictos_output", "source"]


def to_picto_path(pictos: list[str]) -> list[str]:
    """ Same format as the other Panta JSON: '1234.png' """
    return [picto if picto.endswith(".png") else picto + ".png" for picto in pictos]


def prepare(output_dir: Path, train_name: str, test_name: str) -> None:
    token = os.getenv("TOKEN_HF")
    local_dir = snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=["data/*.parquet"], token=token)
    shards = sorted(Path(local_dir).glob("data/*.parquet"))
    if len(shards) == 0:
        raise FileNotFoundError(f"No parquet found for {REPO_ID}")

    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    train, test = [], []
    seen_audio = set()
    sources = Counter()
    for shard in shards:
        parquet_file = pq.ParquetFile(shard)
        for record_batch in tqdm(parquet_file.iter_batches(batch_size=256, columns=COLUMNS), desc=shard.name):
            for row in record_batch.to_pylist():
                sources[row["source"]] += 1
                audio_name = Path(row["audio"]["path"]).name
                if audio_name in seen_audio:
                    raise ValueError(f"Duplicate audio name {audio_name}")
                seen_audio.add(audio_name)

                speech_path = audio_dir / audio_name
                if not speech_path.exists():
                    with open(speech_path, "wb") as f:
                        f.write(row["audio"]["bytes"])

                sample = {
                    "text_input": row["text_input"],
                    "text_output": row["text_output"],
                    "pictos_path_input": to_picto_path(row["pictos_input"]),
                    "pictos_path_output": to_picto_path(row["pictos_output"]),
                    "speech_path": str(speech_path.resolve()),
                }
                if row["source"] in TEST_SOURCES:
                    test.append(sample)
                else:
                    train.append(sample)

    print(f"Sources: {dict(sources)}")
    print(f"Train (without {TEST_SOURCES}): {len(train)} | Test: {len(test)}")
    save_json(str(output_dir / train_name), train)
    save_json(str(output_dir / test_name), test)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=f"Convert {REPO_ID} into Panta JSON")
    parser.add_argument("--output_dir", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument("--train_name", type=str, default="panta_instruct")
    parser.add_argument("--test_name", type=str, default="panta_instruct_test_french_instruct")
    args = parser.parse_args()
    prepare(output_dir=Path(args.output_dir), train_name=args.train_name, test_name=args.test_name)
