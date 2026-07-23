from pathlib import Path

import torch

from panta_gen.data_processing.collate_infer import Text2PictoInstruct
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image
from panta_gen.training.utils import get_available_device


sentence = " J'ai acheté un cheval et un lapin ."
current_path = Path(__file__).resolve()
model_name = str(current_path.parent.parent / "src" / "panta_gen" / "pre_trained_weights" / "pantagruel_v1")
model = PantaMultiModal.from_pretrained(model_name, local_files_only=True)
processor = PantaProcessor.from_pretrained(model_name, local_files_only=True, low_cpu_mem_usage=False)

collate = Text2PictoInstruct(processor)
data = collate([{"text": sentence}])[0]
model.eval()
device = get_available_device()
data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
output = model.generate(
    **data,
    processor=processor,
    output_picto=True,
    output_speech=False,
    max_length_picto=20,
    max_length_text=70,
)
pictogramms = processor.decode_picto(
                output["picto"],
                remove_special_token=True
)
save_concatenated_image(path_list=pictogramms[0], path_to_save="picto.png", path_to_picto=processor.image_processor.path_to_picto)
