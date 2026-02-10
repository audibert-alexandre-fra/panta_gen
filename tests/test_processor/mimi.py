import os
import torch
from panta_gen.data_processing.utils import save_signal_to_wav
from panta_gen.processor.audio_tokenizer import MimiPantaAudioTokenizer
import soundfile as sf
import pytest
from pathlib import Path

@pytest.fixture
def audios():
    path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "audios"
    return [str(path / "100.wav"), str(path / "2.wav")]

def test_init_tokenizer():
    tokenizer = MimiPantaAudioTokenizer(device="cpu")
   

def test_process_audios(audios):
    tokenizer = MimiPantaAudioTokenizer(device="cpu")
    tokens = tokenizer.encode(audios)
    print(tokens)
    print(tokens.audio_codes.shape)


def test_process_audios_with_mask(audios):
    tokenizer = MimiPantaAudioTokenizer(device="cpu")
    mask, tokens = tokenizer.process_input(audios)
    check_tokens = tokenizer.encode(audios).audio_codes
    check_tokens = check_tokens.permute(0, 2, 1)
    # pas de padding left sur le premier element on peut donc faire des tests
    for i in range(tokenizer.num_quantizers):
        assert tokens[0, i + 1, i] == check_tokens[0, 0, i]

    assert len(tokens[mask == 0].unique()) == 1
    assert tokens[mask == 0].unique()[0] == tokenizer.padding_index
    assert tokenizer.padding_index not in tokens[mask == 1]

    



def test_decode_audio(audios):
    
    tokenizer = MimiPantaAudioTokenizer(device="cpu")
    tokens = tokenizer.encode(audios)
    audio = tokenizer.decode(tokens.audio_codes)
    print(audio.shape, tokens)


# def save_wave():
#     tokenizer = MimiPantaAudioTokenizer(device="cpu")
#     audios = ["../../data_exemples/audios/100.wav", "../../data_exemples/audios/101.wav"]
#     tokens = tokenizer.encode(audios)
#     audio = tokenizer.decode(tokens.audio_codes)
#     os.makedirs("test", exist_ok=True)
#     for i, single_audio in enumerate(audio):
#         save_signal_to_wav(single_audio, f"test/{i}.wav", signaling_rate=tokenizer.sampling_rate, expected_sampling_rate=tokenizer.sampling_rate)

if __name__ == '__main__':
    test_process_audios_with_mask()