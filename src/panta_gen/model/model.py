from typing import Any
from torch import nn
from transformers import AutoConfig, Ministral3Config, MistralConfig, PixtralVisionConfig, Mistral3ForConditionalGeneration

from panta_gen.model.panta_encoder import PantaTextGenerator
from torch import LongTensor, FloatTensor
from typing import Any

def build_config(name_text_model, name_audio_model, compress_audio_ratio=100, audio_id_token=24):

    model = Mistral3ForConditionalGeneration.from_pretrained(
        name_text_model,
        device_map="auto",
    )
    config = model.config
    # config = MistralConfig.from_pretrained(name_text_model)
    
    # # Convert dict due to mistral issue
    # config.vision_config = PixtralVisionConfig.from_dict(config.vision_config)
    # config.text_config = Ministral3Config.from_dict(config.text_config)
    
    # add audio config for encoder
    audio_config = AutoConfig.from_pretrained(name_audio_model)
    setattr(config, "audio_config", audio_config)
    setattr(config, "audio_token_id", audio_id_token)
    return config


class PantaMultiModal(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.text_model = PantaTextGenerator(config)
    
    def init_from_pretrained(self, name_text_model, name_audio_model):
        self.text_model.init_from_pretrained(name_text_model, name_audio_model)
    
    def forward(
        self,
        input_ids: LongTensor | None = None,
        attention_mask: LongTensor | None = None,
        pixel_values: FloatTensor | None = None,
        image_sizes: LongTensor | None = None,
        labels: LongTensor | None = None,
        input_features: FloatTensor | None = None,
        attention_mask_audio_encoder: LongTensor | None = None,
        vision_feature_layer: None | int | list[int] = None,
        **kwargs
    ) -> Any:
        return self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            labels=labels,
            vision_feature_layer=vision_feature_layer,
            input_features=input_features,
            attention_mask_audio_encoder=attention_mask_audio_encoder,
            **kwargs
        )


