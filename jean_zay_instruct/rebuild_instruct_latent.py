"""Rebuild the instruct combo parquets with the current latent picto format ([IMG]x4 + [IMG_END] per picto).

The speech tokens (BiCodec, slow without GPU) only depend on the audio and on the number of output text tokens,
which the input picto format does not change: they are replayed from the old parquet, after checking that the
number of text tokens matches. Everything else goes through the real pre-tokenize collate.

Usage: python rebuild_instruct_latent.py <task> <old.parquet> <json> <out.parquet> [--verify N]
  --verify N : for the N first samples, also run the real BiCodec on CPU and check identical output.
"""
import argparse
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from panta_gen.data_processing.base_dataset import dict_task_name_available_task
from panta_gen.data_processing.collate_tokenize_instruct import CollatePreTokenizeInstruct
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

parser = argparse.ArgumentParser()
parser.add_argument("task")
parser.add_argument("old_parquet")
parser.add_argument("json")
parser.add_argument("out")
parser.add_argument("--verify", type=int, default=0)
args = parser.parse_args()

task = dict_task_name_available_task[args.task]
audio_tokenizer = BiCodecPantaTokenizer(device="cpu")
processor = PantaProcessor(
    audio_tokenizer=audio_tokenizer,
    text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
    nb_tokens_per_picto=4,
    picto_input_mode="latent",
)
text_token = audio_tokenizer.special_token.TEXT
real_process_input = audio_tokenizer.process_input
state = {}


def replay_process_input(nb_text_token, audio_paths, global_tokens_conditioning=None):
    old = state["old"]["input_ids_speech"]
    assert len(nb_text_token) == 1
    assert int(nb_text_token[0]) == old.count(text_token), (int(nb_text_token[0]), old.count(text_token))
    tokens = torch.tensor([old], dtype=torch.long)
    if state["verify"]:
        real = real_process_input(nb_text_token, audio_paths, global_tokens_conditioning)[:, :processor.model_max_length]
        assert torch.equal(real, tokens), "replayed speech tokens differ from real BiCodec"
    return tokens


audio_tokenizer.process_input = replay_process_input

old_table = pq.read_table(args.old_parquet)
dataset = UnifiedPantaDataset(datasets=[PantaDataset(name="rebuild", jsons_path=[args.json], task=task, importance=1)])
assert len(dataset) == old_table.num_rows, (len(dataset), old_table.num_rows)
sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=1, rank=0, world_size=1, shuffle=False, apply_upsampling=False)
collate_real = CollatePreTokenizeInstruct(processor=processor)
old_rows = old_table.to_pylist()


def collate_fn(batch):
    # num_workers=0: collate calls are sequential, in sampler order (same as the old pre-tokenization)
    i = state["i"] = state.get("i", -1) + 1
    state["old"] = old_rows[i]
    state["verify"] = i < args.verify
    return collate_real(batch)


dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=collate_fn, num_workers=0, sampler=sampler)

text_cols = {"input_ids", "attention_mask", "labels"}
writer = None
records = []
nb_changed = 0
for i, batch in enumerate(tqdm(dataloader, total=len(dataset))):
    task_val = batch.pop("task")
    record = {k: v.squeeze().tolist() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    record["task"] = task_val.value.name
    old = old_rows[i]
    assert set(record) == set(old), (set(record), set(old))
    # Alignment / unchanged outputs: the supervised text and all picto/speech columns must be identical
    assert [t for t in record["labels"] if t != -100] == [t for t in old["labels"] if t != -100], f"row {i}: labels differ"
    for k in record:
        if k not in text_cols:
            assert record[k] == old[k], f"row {i}: column {k} differs"
    nb_changed += record["input_ids"] != old["input_ids"]
    records.append(record)
    if len(records) >= 1000:
        table = pa.Table.from_pylist(records, schema=old_table.schema)
        writer = writer or pq.ParquetWriter(args.out, old_table.schema)
        writer.write_table(table)
        records = []
if records:
    writer = writer or pq.ParquetWriter(args.out, old_table.schema)
    writer.write_table(pa.Table.from_pylist(records, schema=old_table.schema))
writer.close()
print(f"{args.out}: {len(old_rows)} rows, input_ids changed for {nb_changed}")
