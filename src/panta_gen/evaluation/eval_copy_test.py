""" Inference of an instruct checkpoint on the whole test set (french_instruct, jean_zay_instruct/panta_instruct_test_french_instruct.json)
in copy mode: the expected answer of each sample (text_output) is copied by the model (no text generation) and the decoder
heads produce its pictograms and its speech, in one pass (collate Text2AllInferTranscribe, prompt PROMPT_INSTRUCT_COPY).

Same test set, voice and output format as eval_instruct_test.py (question answering), so both can be compared.

Usage (from src/panta_gen/evaluation/):
    python eval_copy_test.py <checkpoint_name> [--max_examples n] [--device cuda]

<checkpoint_name> is the name of the checkpoint in training/checkpoints, without .safetensors.

Outputs in eval_copy_test/<checkpoint_name>/:
    - audio_copy/: flat folder with <n>.wav / <n>.txt pairs, <n> is the index of the sample in the test set and <n>.txt is
      the copied text (text_output of the sample)
    - results.jsonl: one line per sample with the copied text, the ground truth pictograms and the generated pictograms
"""
import argparse
import json
import logging
import os
from pathlib import Path

import torch
from tqdm import tqdm

from panta_gen.data_processing.collate_infer import Text2AllInferTranscribe
from panta_gen.data_processing.utils import read_json
from panta_gen.evaluation.eval_instruct_test import (
    BASE, DTYPE, MAX_LENGTH_AUDIO, MAX_LENGTH_PICTO, TEST_JSON, save_audio, to_picto_path
)
from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import (
    NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME, load_model_instruct
)
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils import get_available_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CURRENT_PATH = Path(__file__).resolve().parent
OUTPUT_FOLDER = CURRENT_PATH / "eval_copy_test"


@torch.no_grad()
def generate_copy(
        model: PantaMultiModal,
        processor: PantaProcessor,
        collate: Text2AllInferTranscribe,
        text: str,
        device: torch.device,
        audio_generation_kwargs: dict | None = None
    ) -> dict:
    """ Copy one text: pictograms + speech of the text, the text itself is not generated """
    data, _ = collate([{"text_input": text}])
    dtype = next(model.parameters()).dtype
    data = {
        key: (value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device))
        if torch.is_tensor(value) else value
        for key, value in data.items()
    }
    output = model.generate(
        processor=processor,
        **data,
        output_picto=True,
        output_speech=True,
        max_length_audio=MAX_LENGTH_AUDIO,
        max_length_picto=MAX_LENGTH_PICTO,
        audio_generation_kwargs=audio_generation_kwargs,
    )
    return {
        "text": text,
        "picto": to_picto_path(processor.decode_picto(output["picto"], remove_special_token=True)[0]),
        "audio": output["audio"]["audio"][0],
        "global_tokens": data["global_tokens"],
    }


def main(checkpoint_name: str, max_examples: int | None = None, device: torch.device | None = None) -> Path:
    """ Run the copy of the expected answers on the test set and return the path of results.jsonl """
    device = device if device is not None else get_available_device()
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=device),
        text_model_name=TEXT_MODEL_NAME,
        nb_tokens_per_picto=NB_TOKENS_PER_PICTO,
    )
    logging.info(f"Loading checkpoint {checkpoint_name} on {device}")
    model = load_model_instruct(checkpoint_name=checkpoint_name, device=device, base=BASE, dtype=DTYPE)
    # Fixed voice (SPEAKER_TOKENS + speaker_offset), added to the batch by the collate
    collate = Text2AllInferTranscribe(processor)

    dataset = read_json(str(TEST_JSON))
    if max_examples is not None:
        dataset = dataset[:max_examples]
    output_root = OUTPUT_FOLDER / checkpoint_name
    audio_folder = output_root / "audio_copy"
    os.makedirs(audio_folder, exist_ok=True)

    results = []
    for index, sample in enumerate(tqdm(dataset)):
        output = generate_copy(model, processor, collate, sample["text_output"], device)
        save_audio(processor, output["global_tokens"], output, audio_folder, index)
        results.append({
            "copied_text": sample["text_output"],
            "ground_true_picto": sample["pictos_path_output"],
            "generated_picto": output["picto"],
        })

    results_path = output_root / "results.jsonl"
    with open(results_path, "w") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    logging.info(f"{len(results)} samples saved in {results_path}, audio in {audio_folder}")
    return results_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Copy of the expected answers of the french_instruct test set (pictos + speech)")
    parser.add_argument("checkpoint", type=str, help="Name of the checkpoint in training/checkpoints, without .safetensors")
    parser.add_argument("--max_examples", type=int, default=None, help="Only the first n samples of the test set")
    parser.add_argument("--device", type=str, default=None, help="cpu, cuda, ... (default: available device)")
    args = parser.parse_args()
    main(
        checkpoint_name=args.checkpoint,
        max_examples=args.max_examples,
        device=torch.device(args.device) if args.device is not None else None
    )
