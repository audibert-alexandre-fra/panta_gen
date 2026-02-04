import os
import torch
from panta_gen.data_processing.utils import save_signal_to_wav
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer, MimiPantaAudioTokenizer
import soundfile as sf
import pytest
from pathlib import Path

@pytest.fixture
def audios():
    path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "audios"
    return [str(path / "100.wav"), str(path / "2.wav")]

def test_init_tokenizer():
    tokenizer = BiCodecPantaTokenizer(device="cpu")
   

def test_process_audios(audios):
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    semantic_tokens, global_tokens, attention_mask = tokenizer.encode(audios)
    print(semantic_tokens.shape, global_tokens.shape, attention_mask.shape)


def test_process_audios_with_mask(audios):
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    attention_mask_text = torch.ones((2, 5), dtype=torch.int64)
    inputs_ids = tokenizer.process_input(attention_mask_text=attention_mask_text, audio_paths=audios)
    return inputs_ids

def test_decode_audio(audios):
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    global_tokens, semantic_tokens, attention_mask = tokenizer.encode(audios)
    output = tokenizer.decode(semantic_tokens, global_tokens)
    print(len(output))

# def save_wave():
#     tokenizer = BiCodecPantaTokenizer(device="cpu")
#     audios = ["../../data_exemples/audios/100.wav", "../../data_exemples/audios/2.wav"]
#     global_tokens, semantic_tokens, attention_mask = tokenizer.encode(audios)
#     output = tokenizer.decode(semantic_tokens, global_tokens)
#     os.makedirs("test", exist_ok=True)
#     for i, single_audio in enumerate(output):
#         print(single_audio.shape)
#         index =  torch.ceil(attention_mask[i].sum() / attention_mask.shape[1] * len(single_audio.flatten())).long()
#         print(index)
#         single_audio =  single_audio[:index]
#         save_signal_to_wav(single_audio, f"test/{i}.wav", signaling_rate=tokenizer.sampling_rate, expected_sampling_rate=tokenizer.sampling_rate)

if __name__ == '__main__':
    test_process_audios_with_mask(audios())