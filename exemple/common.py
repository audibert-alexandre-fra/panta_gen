""" Shared code of the examples: loads the grid_2 model in bfloat16, runs one inference and saves the outputs.

Each example script builds one sample, picks its collate (data_processing/collate_infer.py) and calls run().
Outputs in exemple/outputs/<name>/: text.txt, picto.png (pictograms side by side), speech.wav.
The voice is fixed by the collates (SPEAKER_TOKENS).
"""
from pathlib import Path

import torch

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image

ROOT = Path(__file__).resolve().parent.parent
PANTA = ROOT / "src" / "panta_gen"
CHECKPOINT = PANTA / "training" / "checkpoints" / "grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5_bf16"
OUTPUT_FOLDER = ROOT / "exemple" / "outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Example inputs
EXAMPLE_PICTOS = ["10133.png", "10135.png", "10138.png", "10139.png", "10140.png",
                  "10141.png", "10142.png", "10143.png", "10144.png", "10145.png"]  # ARASAAC ids
EXAMPLE_SPEECH = str(ROOT / "data_exemples" / "1.wav")


def load() -> tuple[PantaProcessor, PantaMultiModal]:
    """ Processor and model (instruct_fp32 architecture, grid_2 weights), in bfloat16 """
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=DEVICE),
        text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
        speech_model_str="openai/whisper-large-v3",
        compress_audio_ration=4,
        nb_tokens_per_picto=4,
    )
    model = PantaMultiModal.from_pretrained(str(PANTA / "pre_trained_weights" / "instruct_fp32"),
                                            local_files_only=True, torch_dtype=torch.bfloat16)
    model.load_model_safetensors(str(CHECKPOINT))
    model.to(device=DEVICE, dtype=torch.bfloat16).eval()
    return processor, model


@torch.no_grad()
def run(collate_class, sample: dict, name: str) -> None:
    """ One inference with all the outputs (text, pictos, speech), saved in exemple/outputs/<name>/ """
    processor, model = load()
    data, _ = collate_class(processor)([sample])
    # Tensors on the device, float inputs (pictos, Whisper features) in bfloat16 like the model
    data = {key: (value.to(DEVICE, torch.bfloat16) if value.is_floating_point() else value.to(DEVICE)) if torch.is_tensor(value) else value
            for key, value in data.items()}

    output = model.generate(**data, processor=processor, output_picto=True, output_speech=True,
                            max_length_text=200, max_length_picto=100, max_length_audio=1500)

    folder = OUTPUT_FOLDER / name
    folder.mkdir(parents=True, exist_ok=True)
    # Text: generated, or the input text when it is only copied (generate_text=False)
    text = processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip() if data["generate_text"] else sample["text_input"]
    (folder / "text.txt").write_text(text)
    pictos = processor.decode_picto(output["picto"], remove_special_token=True)[0]  # e.g. ["2349.png", ...]
    save_concatenated_image(path_list=pictos, path_to_save=str(folder / "picto.png"), path_to_picto=processor.image_processor.path_to_picto)
    audio = processor.decode_audio(global_tokens=data["global_tokens"], semantic_tokens=output["audio"]["audio"])[0][0]
    processor.audio_tokenizer.save_audio(audio, str(folder / "speech.wav"))

    print(f"Text: {text}\nPictos: {pictos}\nOutputs: {folder}")
