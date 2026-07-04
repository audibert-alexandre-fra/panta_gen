from calendar import c
from pathlib import Path

from torch import nn
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.base_processor import PantaProcessor
import torch


def build_model(checkpoints_path: str, processor: PantaProcessor, config: dict) -> PantaMultiModal:
    """ Simple function to build model from processor and config

    Args:
        checkpoints_path (str): _description_
        processor (PantaProcessor): _description_
        config (dict): _description_

    Returns:
        PantaMultiModal: _description_
    """
    current_path = Path(__file__).resolve().parent
    path_to_load = str(current_path.parent / "pre_trained_weights" / "test_panta_multimodal")
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True)
    model.load_model_safetensors(checkpoints_path)
    model.to(dtype=torch.float32)
    return model



def build_model_instruct(checkpoints_path: str) -> PantaMultiModal:
    """ Simple function to build model from processor and config

    Args:
        checkpoints_path (str): _description_
        processor (PantaProcessor): _description_
        config (dict): _description_

    Returns:
        PantaMultiModal: _description_
    """
    current_path = Path(__file__).resolve().parent
    path_to_load = str(current_path.parent / "pre_trained_weights" / "instruct")
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True)
    model.load_model_safetensors(checkpoints_path)
    #model.to(dtype=torch.float32)
    return model