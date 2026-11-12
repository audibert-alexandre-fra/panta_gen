import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import SpeechToAllInfer, SpeechToAllInferTranscribe
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.utils import read_json
from panta_gen.evaluation.metrics import evaluate_asr, evaluate_text_generation, normalize
from panta_gen.evaluation.utils import build_model, build_model_instruct
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import logging
from tqdm import tqdm
import argparse
import json




def eval_speech_to_text(
        model: nn.Module,
        processor: PantaProcessor,
        dataloader,
        device="cpu"
    ) -> dict[str, float]:
    """ Eval speech_to_text

    Args:
        model (nn.Module): Model; should be PantaModel
        processor (PantaProcessor): PantaProcessor
        dataloader (_type_): Dataloader
        device (str, optional): device to use. Defaults to "cpu".

    Returns:
        dict[str, float]: Dict output, metric with score
    """
    model.eval()
    model.to(device)
    print(model.dtype, device)
    all_generated = []
    all_ground_truth = []
    dtype = next(model.parameters()).dtype
    for index, (data, ground_truth) in tqdm(enumerate(dataloader)):
        data = {
            key: (
                value.to(device=device, dtype=dtype)
                if torch.is_tensor(value) and value.is_floating_point()
                else value.to(device)
                if torch.is_tensor(value)
                else value
            )
            for key, value in data.items()
        }
        output = model.generate(
            **data,
            max_length_text=300,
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
            ground_truth.get("text_output", ground_truth.get("text")),
        )
        print(ground_truth.get("speech_path_output", ground_truth.get("speech")))
        print(f"Generated: {all_generated}, ground truth: {all_ground_truth}")
    score, all_score = evaluate_asr(ground_true=all_ground_truth, generated=all_generated)
        # Save JSON

    return score, all_score


if __name__ == '__main__':

    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "data_evaluation"
        / "ester.json"
    )
    data = read_json(json_path)
    for single in data:
        if normalize(single["text"]) == "":
            print(single)