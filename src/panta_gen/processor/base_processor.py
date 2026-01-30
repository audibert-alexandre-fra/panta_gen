import os
from pathlib import Path
from typing import Literal
import torch
from transformers import AutoProcessor, WhisperFeatureExtractor
from typing_extensions import override
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_mistral_common import MistralCommonBackend
from panta_gen.processor.feature_extractor import PantaFeatureExtractor
from panta_gen.processor.image_processor import ImagePreprocessorPanta



class PantaProcessor(ProcessorMixin):
    add_attributes = ["tokenizer", "image_processor", "feature_extractor"]
    def __init__(
            self,
            model_max_length: int = 2048,
            text_model_name: Literal["mistralai/Ministral-3-8B-Base-2512", "mistralai/Ministral-3-3B-Base-2512"]="mistralai/Ministral-3-8B-Base-2512",
            speech_model_str: Literal["PantagrueLLM/speech-large-14K", "openai/whisper-large-v3"] = "openai/whisper-large-v3",
        ) -> None:
        tokenizer = MistralCommonBackend.from_pretrained(
            text_model_name,
            model_max_length=model_max_length
        )
        image_processor = ImagePreprocessorPanta(
            model_max_length,
            text_model_name,
        )
        if speech_model_str == "openai/whisper-large-v3":
            feature_extractor = WhisperFeatureExtractor.from_pretrained(speech_model_str)
        else:
            feature_extractor = AutoProcessor.from_pretrained(speech_model_str, trust_remote_code=True)
        super().__init__(tokenizer, image_processor, feature_extractor)
    
    def decode_picto(self,
                     tokens: list[torch.Tensor] | list[list[int]],
                     remove_special_token: bool=True,
                     save_image: bool=False,
                     folder_path: str="picto"
        ) -> list[list[int]]:
        os.makedirs(folder_path, exist_ok=True)
        outputs = []
        for index, text in enumerate(tokens):
            outputs.append(self.image_processor.decode(
                text,
                remove_special_token=remove_special_token,
                save_image=save_image,
                path_to_save=os.path.join(folder_path, f"{index}.png")
            )
        )
        return outputs
    
    def encode_picto(
              self,
              images: list[list[str]],
              add_special_text_token: list[int] | None = None
        ) -> list[list[int]]:
        return self.image_processor.encode_batch(
            images,
            add_special_text_token=add_special_text_token
        )
    
    @override
    @classmethod
    def get_attributes(cls):
        attrs = super().get_attributes()
        attrs.extend(cls.add_attributes)
        return attrs


if __name__ == '__main__':
    processor = PantaProcessor()
    a = batch_enc = processor(
        text=["Bonjour à Tous"],
        return_tensors="pt",
        padding=True
    )
    path_data = Path(__file__).resolve().parent.parent.parent.parent / "data_exemples" / "11100.png"
    processor.image_processor.decode([0, 1, 2, 3, 4])
    processor.image_processor.decode(torch.tensor([0, 1, 2, 3, 4]))

