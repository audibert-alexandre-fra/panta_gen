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
            text_model_name: Literal["mistralai/Ministral-3-8B-Base-2512", "mistralai/Ministral-3-3B-Base-2512"]="mistralai/Ministral-3-8B-Base-2512",
            speech_model_str: Literal["PantagrueLLM/speech-large-14K", "openai/whisper-large-v3"] = "openai/whisper-large-v3",
        ) -> None:
        tokenizer = MistralCommonBackend.from_pretrained(text_model_name)
        image_processor = ImagePreprocessorPanta(text_model_name)
        if speech_model_str == "openai/whisper-large-v3":
            feature_extractor = WhisperFeatureExtractor.from_pretrained(speech_model_str)
        else:
            feature_extractor = AutoProcessor.from_pretrained(speech_model_str, trust_remote_code=True)
        super().__init__(tokenizer, image_processor, feature_extractor)
    
    def decode_picto(self, tokens: torch.Tensor | list[int], path_to_save: str="picto.png"):
        self.image_processor.decode(tokens=tokens, path_to_save=path_to_save)
    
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

