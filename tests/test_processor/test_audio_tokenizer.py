import os
import torch
from panta_gen.data_processing.utils import save_signal_to_wav
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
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


def test_process_audios_with_mask(audios):
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    attention_mask_text = torch.ones((2, 5), dtype=torch.int64)
    inputs_ids = tokenizer.process_input(nb_text_token=attention_mask_text.sum(dim=1), audio_paths=audios)
    return inputs_ids

def test_decode_audio(audios):
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    global_tokens, semantic_tokens, attention_mask = tokenizer.encode(audios)
    output = tokenizer.decode(semantic_tokens, global_tokens)

def save_wave():
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    current_path = Path(__file__).resolve().parent
    audios = [str(current_path / "../../data_exemples/audios/100.wav"),  str(current_path / "../../data_exemples/audios/2.wav")]
    global_tokens, semantic_tokens, attention_mask = tokenizer.encode(audios)
    output = tokenizer.decode(semantic_tokens, global_tokens)
    os.makedirs("test", exist_ok=True)
    for i, single_audio in enumerate(output):
        save_signal_to_wav(single_audio, f"test/{i}.wav", signaling_rate=tokenizer.sampling_rate, expected_sampling_rate=tokenizer.sampling_rate)



def test_diff_group():
    tokenizer = BiCodecPantaTokenizer(device="cpu")
    current_path = Path(__file__).resolve().parent
    audios_1 = [str(current_path / "../../data_exemples/audios/100.wav"),  str(current_path / "../../data_exemples/audios/2.wav")]
    audios_2 = [str(current_path / "../../data_exemples/audios/100.wav")]
    global_tokens_1, semantic_tokens_1, attention_mask_1 = tokenizer.encode(audios_1)
    global_tokens_2, semantic_tokens_2, attention_mask_2 = tokenizer.encode(audios_2)
    assert torch.all(global_tokens_1[0] == global_tokens_2[0])
    assert torch.all(semantic_tokens_1[0] == semantic_tokens_2[0])



if __name__ == '__main__':
    save_wave()