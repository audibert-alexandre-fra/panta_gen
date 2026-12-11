""" Text -> pictos inference (beam search 4) of checkpoints on the sentences of ranking_complet.json, added as new systems.

Same generation as the GRPO evaluation (training/utils_grpo.py): text2picto prompt of training (Text2PictoInstruct,
PROMPT_INSTRUCT_COPY_PICTO), hidden states of the reference text by teacher forcing, decoder_picto beam search
(num_beams=4, early_stopping, length_penalty=1, no_repeat_ngram_size=2, [TEXT]/[BOS]/[PAD] suppressed), bf16 autocast.

Usage (from src/panta_gen/evaluation/):
    python infer_ranking_text2picto.py --input ../../../ranking_complet.json --output ../../../ranking_complet_6_systems.json \
        --system 5=grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5 --system 6=grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5_grpo2_picto
"""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from panta_gen.data_processing.collate_infer import Text2PictoInstruct
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils_grpo import encode_text_for_picto, generate_picto_beam_search

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "config_instruct_grpo_picto.yaml"


@torch.no_grad()
def infer(model, processor, collate, sentences, batch_size, device):
    bfloat16 = torch.cuda.is_bf16_supported()
    outputs = []
    for start in tqdm(range(0, len(sentences), batch_size)):
        batch, _ = collate([{"text_input": s} for s in sentences[start:start + batch_size]])
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        hidden, nb_text_tokens = encode_text_for_picto(model, batch, training_type="full_model", bfloat16=bfloat16)
        groups = generate_picto_beam_search(
            decoder=model.decoder_picto,
            processor=processor,
            hidden=hidden,
            nb_text_tokens=nb_text_tokens,
            text_token_id=model.config.text_token_id_picto,
            max_new_tokens=50,
            bfloat16=bfloat16,
            num_beams=4,
        )
        completion = [row[mask.bool()].tolist() for row, mask in zip(groups.completion, groups.completion_mask)]
        for pictos in processor.decode_picto(completion, remove_special_token=True):
            outputs.append([int(str(p).removesuffix(".png")) for p in pictos])
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--system", action="append", required=True, help="<system_id>=<checkpoint in training/checkpoints>")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    config = read_config(CONFIG)
    device = "cuda"
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
    )
    collate = Text2PictoInstruct(processor)
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    sentences = [item["sentence"] for item in data]

    model = PantaMultiModal.from_pretrained(str(ROOT / "pre_trained_weights" / "instruct_fp32"), local_files_only=True, torch_dtype=torch.float32)
    for spec in args.system:
        system_id, checkpoint = spec.split("=", 1)
        missing, unexpected = model.load_model_safetensors(str(ROOT / "training" / "checkpoints" / checkpoint))
        assert not unexpected and all(k.endswith("lm_head.weight") for k in missing), (missing[:5], unexpected[:5])
        model.to(device).eval()
        predictions = infer(model, processor, collate, sentences, args.batch_size, device)
        for item, pictos in zip(data, predictions):
            item["translations"] = [t for t in item["translations"] if t["system_id"] != int(system_id)]
            item["translations"].append({"system_id": int(system_id), "picto_translation": pictos, "checkpoint": checkpoint})
        print(f"System {system_id} ({checkpoint}): {len(predictions)} sentences")

    Path(args.output).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
