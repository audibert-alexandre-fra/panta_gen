

from pathlib import Path

import pytest
from torch.accelerator import current_accelerator
from panta_gen.model.model import PantaMultiModal, build_config, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


@pytest.fixture(scope="session")
def model():
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent / "src/panta_gen/model/test_panta_multimodal"
    config = read_config(
        Path(__file__).resolve().parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"],
    )
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    return model

if __name__ == '__main__':
    model()