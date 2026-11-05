""" Quick look at the picto2text outputs of a grid search checkpoint, on a few examples spread over a parquet.

Only the validation split (the last 256 rows of panta_wikipedia, the last parquet: see ParquetPantaDataset.split_dataset)
was never seen in training: for the other datasets, the examples are part of the training data.

The model is built as in training_multi_gpu_pre_tokenize.py, the prompt is compared to the one of the parquet.
Writes jean_zay_ptt/grid_search/quick_test_output_<dataset>.json.

Usage (from jean_zay_ptt/): srun uv run --no-sync python -u ../src/panta_gen/evaluation/picto2text_quick_test.py \\
    --dataset panta_tatoeba --nb_examples 10
With --examples_json <name>: examples of jean_zay_ptt/grid_search/<name>.json (text_input, pictos_input, source): the
reference is the question.
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_PICTO2TEXT
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent.parent
CHECKPOINT = "picto_to_text_instruct_fp32_adapter_decoder_lr_2e-5_beta2_0.999_wd_0.01_best"
FOLDER_PARQUET = ROOT_REPO / "jean_zay_ptt" / "data"
FOLDER_OUTPUT = ROOT_REPO / "jean_zay_ptt" / "grid_search"
VAL_DATASET = "panta_wikipedia"
NB_SAMPLES_VAL = 256
INST_END_TOKEN_ID = 4
MAX_NEW_TOKENS = 80


def load_examples(dataset: str, nb_examples: int) -> list[dict]:
    table = pq.read_table(FOLDER_PARQUET / f"{dataset}_picto2text.parquet", columns=["input_ids", "labels", "pictos_path_input"])
    # Examples of the validation split only for the validation dataset, spread over the whole file otherwise
    start = table.num_rows - NB_SAMPLES_VAL if dataset == VAL_DATASET else 0
    size = table.num_rows - start
    return [table.slice(start + int((i + 0.5) * size / nb_examples), 1).to_pylist()[0] for i in range(nb_examples)]


def load_examples_json(name: str) -> list[dict]:
    examples = json.loads((FOLDER_OUTPUT / f"{name}.json").read_text(encoding="utf-8"))
    return [{"pictos_path_input": [[f"{picto}.png" for picto in example["pictos_input"]]],
             "reference": example["text_input"], "source": example["source"]} for example in examples]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=VAL_DATASET)
    parser.add_argument("--nb_examples", type=int, default=3)
    parser.add_argument("--examples_json", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=CHECKPOINT)
    args = parser.parse_args()
    device = "cuda"
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
        speech_model_str="openai/whisper-large-v3",
        compress_audio_ration=4,
    )
    model = PantaMultiModal.from_pretrained(str(CURRENT_PATH.parent / "pre_trained_weights" / "instruct_fp32"),
                                            local_files_only=True, torch_dtype=torch.float32)
    missing, unexpected = model.load_model_safetensors(str(CURRENT_PATH.parent / "training" / "checkpoints" / args.checkpoint))
    print(f"Checkpoint {args.checkpoint}: {len(missing)} missing keys {sorted(missing)[:5]}, {len(unexpected)} unexpected keys {sorted(unexpected)[:5]}")
    model.to(device=device, dtype=torch.float32).eval()

    results = []
    examples = load_examples_json(args.examples_json) if args.examples_json else load_examples(args.dataset, args.nb_examples)
    for example in examples:
        pictos = example["pictos_path_input"][0]
        messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT_INSTRUCT_PICTO2TEXT},
                                                 {"type": "pictos", "pictos_path": pictos}]}]
        inputs = processor(text=[processor.apply_chat_template(inputs=messages)[0]], images=[pictos], return_tensors="pt")
        same_prompt = None
        if "input_ids" in example:
            parquet_ids = example["input_ids"]
            same_prompt = inputs["input_ids"][0].tolist() == parquet_ids[:parquet_ids.index(INST_END_TOKEN_ID) + 1]
        inputs = {key: value.to(device=device, dtype=torch.float32) if value.is_floating_point() else value.to(device)
                  for key, value in inputs.items() if torch.is_tensor(value)}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model.generate(processor=processor, **inputs, generate_text=True, output_picto=False,
                                    output_speech=False, max_length_text=MAX_NEW_TOKENS)
        result = {
            "pictos": pictos,
            "source": example.get("source"),
            "reference": example["reference"] if "reference" in example else processor.tokenizer.decode(torch.tensor([[x for x in example["labels"] if x != -100]]), skip_special_tokens=True)[0].strip(),
            "generated": processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip(),
            "same_prompt_as_training": same_prompt,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)
        results.append(result)
    (FOLDER_OUTPUT / f"quick_test_output_{args.examples_json or args.dataset}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
