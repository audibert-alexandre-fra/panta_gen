import os
from pathlib import Path

from transformers.audio_utils import load_audio
import logging
import argparse

from panta_gen.model.bicodec_tokenizer import BiCodecTokenizer
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.training.utils import get_available_device

logging.basicConfig(level=logging.INFO)

def build_audio_baseline():
    logging.info(f" model name ")
    current_path = current_dir = Path(__file__).resolve().parent
    device = get_available_device()
    logging.info(f" Device used during evaluation: {device}")
    model = BiCodecPantaTokenizer(device=device)
    # print(path_to_model)
    # model.load_trained_model(path_to_model=path_to_model)
    os.makedirs("audio_trained", exist_ok=True)
    current_dir = current_path.parent.parent.parent / "data_exemples" / "audios"
    for index, file in enumerate(current_dir.glob("*.wav")):
        gobal_tokens, sementic_tokens, attention_mask = model.encode([str(file)])
        audio_reconstructed = model.decode(semantic_tokens=sementic_tokens, acoustic_tokens=gobal_tokens)
        print(audio_reconstructed)
        model.save_audio(audio_array=audio_reconstructed[0], path_to_save=f"{index}.wav")
        # save_audio(audio_reconstructed, f"audio_trained/{file.stem}.wav", SAMPLING_RATE)
        if index > 10:
            break

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    build_audio_baseline()
