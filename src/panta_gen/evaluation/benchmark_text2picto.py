""" Generation time of text2picto (PantaMultiModal.generate, generate_text=False, output_picto=True: frozen LLM forward on
the copy prompt + text, then decoder_picto beam search 4, max 50 pictos), as in the application (bf16 autocast).

Two text sets, batches of --batch_size sentences:
    - medical: corpus_medical_v2.json (short caregiver sentences, median 6 words)
    - general: texts of dataset_instruct_judged/grpo/compare_grpo7.json (val rows of the GRPO grid: text2picto sentences,
      transcriptions and LLM answers, longer)
For each set: --warmup untimed batches, then --repeats timed batches (CUDA synchronized), each one = the same --batch_size
sentences drawn once with a fixed seed. Reported: tokenization (collate, CPU), generate (GPU), total, per sentence, also
for a batch of 1 (latency of one request).

Usage (from jean_zay_instruct/): python ../src/panta_gen/evaluation/benchmark_text2picto.py [--model PATH] [--batch_size 32]
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import TextToPictoInstructCollate
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

CURRENT_PATH = Path(__file__).resolve().parent
ROOT = CURRENT_PATH.parent.parent.parent
MEDICAL = CURRENT_PATH / "picto2text_system1" / "corpus_medical_v2.json"
GENERAL = ROOT / "dataset_instruct_judged" / "grpo" / "compare_grpo7.json"


def load_texts() -> dict[str, list[str]]:
    medical = [row["src"] for row in json.loads(MEDICAL.read_text())]
    general = list(dict.fromkeys(sample["text"] for sample in json.loads(GENERAL.read_text())["samples"]))
    return {"medical": medical, "general": general}


@torch.no_grad()
def time_batch(model, processor, collate, texts: list[str]) -> dict[str, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    batch = collate([{"text_input": text, "pictos_path_output": [], "task": AvailableTasks.TEXT2PICTO} for text in texts], processor)
    inputs = {key: batch[key].to("cuda") for key in ("input_ids", "attention_mask", "labels")}
    torch.cuda.synchronize()
    middle = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model.generate(processor=processor, **inputs, generate_text=False, output_picto=True, output_speech=False,
                                max_length_picto=50)
    torch.cuda.synchronize()
    end = time.perf_counter()
    pictos = processor.decode_picto(output["picto"], remove_special_token=True)
    return {"collate": middle - start, "generate": end - middle, "total": end - start,
            "pictos": statistics.mean(len(p) for p in pictos), "text_tokens": float((inputs["labels"] != -100).sum(dim=1).float().mean())}


def summarize(name: str, runs: list[dict], batch_size: int) -> dict:
    out = {"set": name, "batch_size": batch_size, "nb_runs": len(runs)}
    for key in ("collate", "generate", "total"):
        values = [run[key] for run in runs]
        out[f"{key}_mean_s"] = statistics.mean(values)
        out[f"{key}_std_s"] = statistics.stdev(values) if len(values) > 1 else 0.0
    out["per_sentence_ms"] = 1000 * out["total_mean_s"] / batch_size
    out["mean_pictos"] = runs[0]["pictos"]
    out["mean_text_tokens"] = runs[0]["text_tokens"]
    print(f"{name:8s} batch {batch_size:3d}: total {out['total_mean_s']:.3f} ± {out['total_std_s']:.3f} s "
          f"(collate {1000 * out['collate_mean_s']:.1f} ms, generate {out['generate_mean_s']:.3f} s), "
          f"{out['per_sentence_ms']:.1f} ms / sentence, {out['mean_pictos']:.1f} pictos, {out['mean_text_tokens']:.1f} text tokens", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(CURRENT_PATH.parent / "pre_trained_weights" / "instruct_grpo_audio_wer_picto_min_fp32"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", default="benchmark_text2picto.json")
    args = parser.parse_args()

    processor = PantaProcessor(audio_tokenizer=BiCodecPantaTokenizer(device="cpu"), text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
                               speech_model_str="openai/whisper-large-v3", compress_audio_ration=4)
    model = PantaMultiModal.from_pretrained(args.model, local_files_only=True, dtype=torch.float32)
    model.to(device="cuda", dtype=torch.float32).eval()
    print(f"Model {args.model} on {torch.cuda.get_device_name()}", flush=True)
    collate = TextToPictoInstructCollate()
    results = []
    for name, texts in load_texts().items():
        rng = random.Random(0)
        for batch_size, repeats in ((args.batch_size, args.repeats), (1, args.repeats)):
            batch = rng.sample(texts, batch_size)
            for _ in range(args.warmup):
                time_batch(model, processor, collate, batch)
            runs = [time_batch(model, processor, collate, batch) for _ in range(repeats)]
            results.append(summarize(name, runs, batch_size))
    Path(args.output).write_text(json.dumps({"model": args.model, "gpu": torch.cuda.get_device_name(), "results": results}, indent=1))


if __name__ == "__main__":
    main()
