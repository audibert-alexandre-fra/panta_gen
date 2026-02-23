""" Evaluation for Picto to Text"""
import os
from pathlib import Path
import numpy as np
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, SpeechToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.evaluation.eval_speech_to_text import build_model
from panta_gen.evaluation.metrics import evaluate_text_generation
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import logging
from tqdm import tqdm


def eval_picto_to_text(
        model: nn.Module,
        processor: PantaProcessor,
        dataloader,
        device="cpu"
    ) -> dict[str, float]:
    """ Function to eval Picto2Text Model

    Args:
        model (nn.Module): Model
        processor (PantaProcessor): Processor
        dataloader (_type_): Dataloader
        device (str, optional): device to use. Defaults to "cpu".

    Returns:
        dict[str, float]: Dict output, metric with score
    """
    # Set the model in eval mode
    model.eval()
    all_generated = []
    all_ground_truth = []
    for index, (data, ground_truth) in tqdm(enumerate(dataloader)):
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        output = model.generate(
            **data,
            processor=processor,
            output_picto=False,
            output_speech=False,
        )
        all_generated.extend(
            processor.tokenizer.decode(
                output["text"],
                skip_special_tokens=True
            )
        )
        all_ground_truth.extend(
            ground_truth["text"],
        )
    logging.info(f"Generated {len(all_generated)} samples")
    logging.info(f" ground true {all_ground_truth[0]}")
    logging.info(f" generated {all_generated[0]}")
    return evaluate_text_generation(ground_true=all_ground_truth, generated=all_generated)




if __name__ == '__main__':
    name_config = "config_test_common_voice.yaml"
    checkpoint_name = "test_common_voice_2"
    name_dataset = "test_processed.json"

    device = get_available_device() # Get the device if we want to use gpu
    checkpoint_path = (
        Path(__file__).resolve().parent.parent
        / "training"
        / "checkpoints"
        / f"{checkpoint_name}"
    ) # Checkpoints training

    checkpoint_path = str(checkpoint_path)
    if not os.path.exists(checkpoint_path+".safetensors"):
        raise Exception(f"Checkpoint {checkpoint_path} not found")

    config = read_config(
        Path(__file__).resolve().parent.parent
        / "config"
        / f"{name_config}"
    ) # Read config

    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    ) # Panta processor

    model = build_model(
        checkpoints_path=checkpoint_path,
        processor=processor,
        config=config
    ).to(device) # Build model with the according device

    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "datasets"
        / f"{name_dataset}"
    ) # Path to the dataset

    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.PICTO2TEXT,
    ) # Task is pcto to text
    collate = PictoToaAllInfer(processor) # Collate is Picto to all because only picto as input
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate,
    )
    results = eval_picto_to_text(
        model=model,
        processor=processor,
        dataloader=dataloader,
        device=device
    )
    print(results)
