

from pathlib import Path

import pytest
import torch
from torch.accelerator import current_accelerator
from panta_gen.model.model import PantaMultiModal, build_config, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


@pytest.fixture(scope="session")
def model():
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent / "src/panta_gen/pre_trained_weights/test_panta_multimodal"
    config = read_config(
        Path(__file__).resolve().parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    return model


@pytest.fixture(scope="session")
def model_instruct():
    # Model built from the pre-trained weights and saved in float32 (src/panta_gen/model/save_reload_model.py)
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent / "src/panta_gen/pre_trained_weights/instruct_fp32"
    config = read_config(
        Path(__file__).resolve().parent.parent
        / "src"
        / "panta_gen"
        / "config_instruct"
        / "config.yaml"
    )
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True, dtype=torch.float32)
    wrong_dtype = [name for name, param in model.named_parameters() if param.is_floating_point() and param.dtype != torch.float32]
    assert not wrong_dtype, f"The test model should be fully in float32: {wrong_dtype[:10]}"
    return model


if __name__ == '__main__':
    model()