""" Quick look at the text2speech output of a grid search checkpoint: one sentence, with the voice of a reference audio.

The prompt is the one of the training (PROMPT_INSTRUCT_COPY_SPEECH, the assistant copies the text), the model is built as in
training_multi_gpu_pre_tokenize.py. Writes generated.wav and reference.wav in jean_zay_tts/grid_search/quick_test_output/.

Usage (from jean_zay_tts/): srun uv run --no-sync python -u ../src/panta_gen/evaluation/text2speech_quick_test.py \\
    --sentence "Bonjour" --reference_audio /path/to/voice.wav
"""
import argparse
import shutil
from pathlib import Path

import torch

from panta_gen.data_processing.collate_infer import Text2SpeechInstructInferenceNoGenerate
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent.parent
CHECKPOINT = "text_to_speech_instruct_fp32_adapter_decoder_lr_1e-4_beta2_0.95_wd_0.01_best"
FOLDER_OUTPUT = ROOT_REPO / "jean_zay_tts" / "grid_search" / "quick_test_output"
MAX_LENGTH_AUDIO = 1000
SEED = 50


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence", type=str, required=True)
    parser.add_argument("--reference_audio", type=str, required=True)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda"
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=device),
        text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
        speech_model_str="openai/whisper-large-v3",
        compress_audio_ration=4,
    )
    model = PantaMultiModal.from_pretrained(str(CURRENT_PATH.parent / "pre_trained_weights" / "instruct_fp32"),
                                            local_files_only=True, torch_dtype=torch.float32)
    missing, unexpected = model.load_model_safetensors(str(CURRENT_PATH.parent / "training" / "checkpoints" / CHECKPOINT))
    print(f"Checkpoint {CHECKPOINT}: {len(missing)} missing keys {sorted(missing)[:5]}, {len(unexpected)} unexpected keys {sorted(unexpected)[:5]}")
    model.to(device=device, dtype=torch.float32).eval()

    data, _ = Text2SpeechInstructInferenceNoGenerate(processor)([{"text": args.sentence}])
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
    global_tokens, _ = processor.encode_audio([args.reference_audio])
    global_tokens = torch.stack(global_tokens).to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model.generate(**data, processor=processor, output_picto=False, output_speech=True,
                                global_tokens=global_tokens, max_length_audio=MAX_LENGTH_AUDIO)
    semantic_tokens = output["audio"]["audio"]
    print(f"Sentence: {args.sentence}\nNumber of generated tokens: {semantic_tokens[0].shape}")

    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    audios = processor.decode_audio(global_tokens=global_tokens, semantic_tokens=semantic_tokens)
    processor.audio_tokenizer.save_audio(audios[0][0], str(FOLDER_OUTPUT / "generated.wav"))
    shutil.copy(args.reference_audio, FOLDER_OUTPUT / "reference.wav")
    print(f"Duration: {len(audios[0][0]) / processor.audio_tokenizer.sampling_rate:.2f} s -> {FOLDER_OUTPUT}")


if __name__ == "__main__":
    main()
