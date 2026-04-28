from transformers import Mistral3ForConditionalGeneration, FineGrainedFP8Config
from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend
import torch
from panta_gen.model.model import PantaMultiModal
from pathlib import Path

from panta_gen.read_config import read_config


def test_instruct_model():
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/pre_trained_weights/instruct"
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    model.to("cuda")
    # Vérifie chaque composant
    model.text_model.language_model.set_attn_implementation("flash_attention_2")
    model.text_model.audio_encoder.set_attn_implementation("flash_attention_2")
    model.text_model.vision_tower.set_attn_implementation("flash_attention_2")
    model.decoder_audio.set_attn_implementation("flash_attention_2")
    model.decoder_picto.set_attn_implementation("flash_attention_2")
    import flash_attn
    print(model.text_model.language_model.config._attn_implementation)   # ou model.text_model
    print(model.text_model.vision_tower.config._attn_implementation)
    print(model.text_model.audio_encoder.config._attn_implementation)    # Whisper
    print(model.decoder_audio.config._attn_implementation)
    print(model.decoder_picto.config._attn_implementation)    # Whisper

    

if __name__ == '__main__':
    test_instruct_model()

