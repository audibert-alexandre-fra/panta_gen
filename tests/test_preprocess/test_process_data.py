

from pathlib import Path

import pytest

from panta_gen.data_processing.process_json import process_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)
path = Path(__file__).resolve().parent.parent.parent

@pytest.mark.parametrize(
    "path_to_json",
    [
        str(path / "datasets" / "train_test.json"),
        str(path / "data_exemples" / "text_to_speech_tar.json")
    ]
)
def test_processed_data(path_to_json):
    data = process_json(json_path=path_to_json, processor=processor, name_json="test_processed")
    assert isinstance(data, list)
    assert len(data) > 0


if __name__ == '__main__':
    test_processed_data(str(path / "data_exemples" / "text_to_speech_tar.json"))