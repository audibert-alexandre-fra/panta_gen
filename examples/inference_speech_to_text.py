import os
from pathlib import Path

from dotenv import load_dotenv
import torch

from panta_gen.data_processing.collate_infer import SpeechToAllInferInstruct, Text2PictoInstruct
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image
from panta_gen.training.utils import get_available_device
load_dotenv()


token_hugging_face = os.getenv('TOKEN_HF', None)

speech_path = '../data_exemples/audios/100.wav'
current_path = Path(__file__).resolve()
model = PantaMultiModal.from_pretrained("audibeal74/panta_test", token=token_hugging_face)
processor = PantaProcessor.from_pretrained("audibeal74/panta_test", token=token_hugging_face, low_cpu_mem_usage=False)
collate = SpeechToAllInferInstruct(processor)
data = collate([{"speech_path": speech_path}])[0]
model.eval()
device = get_available_device()
dtype = next(model.parameters()).dtype
data = {
    key: (
        value.to(device=device, dtype=dtype)
        if torch.is_tensor(value) and value.is_floating_point()
        else value.to(device)
        if torch.is_tensor(value)
        else value
    )
    for key, value in data.items()
}
output = model.generate(
    **data,
    processor=processor,
    output_picto=True,
    output_speech=False,
    max_length_text=100,
)
text = processor.decode(
                output["text"],
                skip_special_tokens=True
)
print(f"Transcription: {text}")
