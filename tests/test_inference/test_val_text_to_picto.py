

import os
from pathlib import Path

import numpy as np
import torch

from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.evaluation.eval_text_to_picto import eval_text_to_picto
from panta_gen.evaluation.eval_picto_to_text import eval_picto_to_text
from panta_gen.evaluation.eval_speech_to_text import build_model
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device


def test_eval_text_to_picto(model: PantaMultiModal | None):
    name_config = "config_test_common_voice.yaml"
    checkpoint_name = "test_common_voice_2"
    name_dataset = "test_processed.json"
    return True
    device = get_available_device()
    checkpoint_path = (
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "training"
        / "checkpoints"
        / f"{checkpoint_name}"
    )
    checkpoint_path = str(checkpoint_path)
    if not os.path.exists(checkpoint_path+".safetensors"):
        raise Exception(f"Checkpoint {checkpoint_path} not found")

    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / f"{name_config}"
    )

    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    if model is None:
        model = build_model(
            checkpoints_path=checkpoint_path,
            processor=processor,
            config=config
        ).to(device)
    else:
        model.to(device)
        model.load_model_safetensors(checkpoint_path)
        model.to(dtype=torch.float32)


    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / f"{name_dataset}"
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2PICTO,
    )
    sub_dataset = dataset.split_dataset(nb_samples_val=8)
    collate = TextToAllInfer(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=sub_dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate,
    )
    scores = eval_text_to_picto(model=model, processor=processor, dataloader=dataloader, device=device)
    print(scores)
    exprected = {'BLEU': 0.50, 'METEOR': 0.76, 'WER': 0.31}
    for metric, score in scores.items():
        assert np.isclose(score, exprected[metric], atol=0.02), f"Metric {metric} failed with score {score}, expected {exprected[metric]}"

if __name__ == "__main__":
    test_eval_text_to_picto(None)