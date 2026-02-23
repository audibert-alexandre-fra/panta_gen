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
    config_model = build_config_model(config=config, processor=processor)
    model = PantaMultiModal(config_model)
    model.load_model_safetensors(checkpoints_path)
    model.to(dtype=torch.float32)
    return model