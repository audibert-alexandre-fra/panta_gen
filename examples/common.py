""" Shared code of the examples: loads the Panta model, runs one inference and saves the outputs.

Each example script builds one sample, picks its collate (data_processing/collate_infer.py) and calls run().
Outputs in examples/outputs/<name>/: text.txt, picto.png (pictograms side by side), speech.wav.
The voice is fixed by the collates (SPEAKER_TOKENS).

Model choice (model and processor come from the same place), by priority:
    1. --model on the command line: an alias of MODELS (grpo, sft), a Hugging Face repo id or a local folder
       in the layout written by export_hf.py (model, processor_config.json, tekken.json, audio_tokenizer/)
    2. PANTA_MODEL (.env or environment): same values
    3. DEFAULT_MODEL (grpo)
e.g. uv run python examples/question_text.py --model sft
"""
import argparse
import os
from pathlib import Path

import torch
from dotenv import load_dotenv

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
PANTA = ROOT / "src" / "panta_gen"
# Published models: same processor (tokenizer, Whisper features, picto vocabulary, BiCodec) and same LLM / encoders,
# only the decoder heads (speech, pictos) differ
MODELS = {
    "grpo": "PantagrueLLM/panta-gen-grpo",  # final model: SFT + decoders refined by GRPO (speech and pictos)
    "sft": "PantagrueLLM/panta-gen-sft",    # SFT model (multitask), before GRPO
}
DEFAULT_MODEL = "grpo"
TOKEN_HF = os.getenv("TOKEN_HF", None)
OUTPUT_FOLDER = ROOT / "examples" / "outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

# Example inputs
EXAMPLE_PICTOS = ["10133.png", "10135.png", "10138.png", "10139.png", "10140.png",
                  "10141.png", "10142.png", "10143.png", "10144.png", "10145.png"]  # ARASAAC ids
EXAMPLE_SPEECH = str(ROOT / "data_exemples" / "1.wav")


def resolve_model() -> str:
    """ Model to load: --model, else PANTA_MODEL, else DEFAULT_MODEL; an alias of MODELS is replaced by its repo """
    parser = argparse.ArgumentParser(description="Panta inference example")
    parser.add_argument("--model", default=os.getenv("PANTA_MODEL", DEFAULT_MODEL),
                        help=f"alias ({', '.join(MODELS)}), Hugging Face repo id or local folder (default: PANTA_MODEL or {DEFAULT_MODEL})")
    model = parser.parse_args().model
    return MODELS.get(model, model)


def load() -> tuple[PantaProcessor, PantaMultiModal]:
    """ Processor and model, in bfloat16 """
    model_name = resolve_model()
    print(f"Model: {model_name}")
    processor = PantaProcessor.from_pretrained(model_name, token=TOKEN_HF)
    model = PantaMultiModal.from_pretrained(model_name, token=TOKEN_HF, torch_dtype=DTYPE)
    model.to(device=DEVICE, dtype=DTYPE).eval()
    return processor, model


@torch.no_grad()
def run(collate_class, sample: dict, name: str) -> None:
    """ One inference with all the outputs (text, pictos, speech), saved in examples/outputs/<name>/ """
    processor, model = load()
    data, _ = collate_class(processor)([sample])
    # Tensors on the device, float inputs (pictos, Whisper features) in the model dtype
    data = {key: (value.to(DEVICE, DTYPE) if value.is_floating_point() else value.to(DEVICE)) if torch.is_tensor(value) else value
            for key, value in data.items()}

    output = model.generate(**data, processor=processor, output_picto=True, output_speech=True,
                            max_length_text=200, max_length_picto=100, max_length_audio=1500)

    folder = OUTPUT_FOLDER / name
    folder.mkdir(parents=True, exist_ok=True)
    # Text: generated, or the input text when it is only copied (generate_text=False)
    text = processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip() if data["generate_text"] else sample["text_input"]
    (folder / "text.txt").write_text(text)
    pictos = processor.decode_picto(output["picto"], remove_special_token=True)[0]  # e.g. ["2349.png", ...]
    save_concatenated_image(path_list=pictos, path_to_save=str(folder / "picto.png"), path_to_picto=os.getenv("PATH_TO_PICTO"))
    audio = processor.decode_audio(global_tokens=data["global_tokens"], semantic_tokens=output["audio"]["audio"])[0][0]
    processor.audio_tokenizer.save_audio(audio, str(folder / "speech.wav"))

    print(f"Text: {text}\nPictos: {pictos}\nOutputs: {folder}")
