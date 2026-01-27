from pathlib import Path
import soundfile as sf
import pytest
import torch

from panta_gen.processor.base_processor import PantaProcessor


@pytest.mark.parametrize(
    ("sound_inputs", "speech_model_str"),
    (
        (Path(__file__).resolve().parent.parent.parent / "data_exemples" / "1.wav", "openai/whisper-large-v3"),
        ([Path(__file__).resolve().parent.parent.parent / "data_exemples" / "1.wav"], "PantagrueLLM/speech-large-14K"),
    )
)

def test_simple_image_encoding(sound_inputs, speech_model_str):
    processor = PantaProcessor(speech_model_str=speech_model_str)
    wav, curr_sample_rate = sf.read(sound_inputs, dtype="float32")
    feats = torch.from_numpy(wav).float()
    # Note: please normalize the audio if not using AutoProcessor
    output = processor(audio=feats, sampling_rate=curr_sample_rate)
    return output


if __name__ == '__main__':
    print(
        test_simple_image_encoding(Path(__file__).resolve().parent.parent.parent / "data_exemples" / "1.wav",
                                   speech_model_str="PantagrueLLM/speech-large-14K")
    )


