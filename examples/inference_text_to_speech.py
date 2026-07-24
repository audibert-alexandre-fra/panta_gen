import os
from pathlib import Path

import torch

from panta_gen.data_processing.collate_infer import Text2SpeechInstructInferenceNoGenerate
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils import get_available_device
from dotenv import load_dotenv

load_dotenv()


token_hugging_face = os.getenv('TOKEN_HF', None)

sentence = " Pantagruel est un modèle pouvant traiter plusieurs modalités, notamment le texte, la parole et les pictogrammes ."
current_path = Path(__file__).resolve()
model_name = str(current_path.parent.parent / "src" / "panta_gen" / "pre_trained_weights" / "pantagruel_v1")

model = PantaMultiModal.from_pretrained("audibeal74/panta_test", token=token_hugging_face)
processor = PantaProcessor.from_pretrained("audibeal74/panta_test", token=token_hugging_face, low_cpu_mem_usage=False)

collate = Text2SpeechInstructInferenceNoGenerate(processor)
data = collate([{"text": sentence}])[0]
model.eval()
device = get_available_device()
data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
global_tokens = SPEAKER_TOKENS.to(device).reshape(1, -1)
output = model.generate(
    **data,
    processor=processor,
    output_picto=False,
    output_speech=True,
    global_tokens=global_tokens,
    max_length_audio=1500,
    max_length_text=70,
)

processor.decode_audio(
    global_tokens=global_tokens,
    semantic_tokens=output["audio"]["audio"],
    save_audio=True,
    folder_path="single_sentence"
)


