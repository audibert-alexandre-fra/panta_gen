import os
from pathlib import Path
import shutil

import torch

from panta_gen.data_processing.utils import save_signal_to_wav
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer

tokenizer = BiCodecPantaTokenizer(device="cpu")
path_to_data = Path(__file__).resolve().parent.parent.parent.parent / "data_exemples" / "test_change_voice"

shutil.copy(str(path_to_data / "ref.mp3"), "audio/ref.mp3")
global_tokens_ref, semantic_tokens_ref, attention_mask_ref = tokenizer.encode(["audio/ref.mp3"])


print(global_tokens_ref.shape, semantic_tokens_ref.shape, attention_mask_ref.shape)
for audio in os.listdir(path_to_data):
    global_tokens, _, _ = tokenizer.encode([str(path_to_data / audio)])
    output = tokenizer.decode(semantic_tokens_ref, global_tokens)
    save_signal_to_wav(output, f"audio/generate{audio}", signaling_rate=tokenizer.sampling_rate, expected_sampling_rate=tokenizer.sampling_rate)