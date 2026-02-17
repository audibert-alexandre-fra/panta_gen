

from pathlib import Path

import pytest
from panta_gen.model.model import PantaMultiModal, build_config, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


@pytest.fixture(scope="session")
def model():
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
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    config_model = build_config_model(config=config, processor=processor)
    model = PantaMultiModal(config_model)
    return model
