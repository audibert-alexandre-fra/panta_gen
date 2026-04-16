import os
from pathlib import Path
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import SpeechToAllInfer, SpeechToAllInferInstruct
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.evaluation.metrics import evaluate_text_generation
from panta_gen.evaluation.utils import build_model, build_model_instruct
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import logging
from tqdm import tqdm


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
        print(ground_truth["speech"])
        print(f"Generated: {all_generated[-1]}, ground truth: {all_ground_truth[-1]}")
    return evaluate_text_generation(ground_true=all_ground_truth, generated=all_generated)


if __name__ == '__main__':
    name_config = "config_test_common_voice.yaml"
    checkpoint_name = "speech_instuct_step_20000"
    dataset_name = "test_processed.json"
    max_nb_exemples = 20
    instruct = True

    device = get_available_device()
    checkpoint_path = (
        Path(__file__).resolve().parent.parent
        / "training"
        / "checkpoints"
        / f"{checkpoint_name}"
    )
    checkpoint_path = str(checkpoint_path)
    if not os.path.exists(checkpoint_path+".safetensors"):
        raise Exception(f"Checkpoint {checkpoint_path} not found")

    config = read_config(
        Path(__file__).resolve().parent.parent
        / "config"
        / f"{name_config}"
    )

    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    model = build_model(
        checkpoints_path=checkpoint_path,
        processor=processor,
        config=config
    )

    if instruct:
        model = build_model_instruct(
            checkpoints_path=checkpoint_path,
        )
    else:
        model = build_model(
            checkpoints_path=checkpoint_path,
            processor=processor,
            config=config
        )

    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "datasets"
        / dataset_name
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.SPEECH2TEXT,
    )
    sub_dataset = dataset.split_dataset(nb_samples_val=max_nb_exemples, shuffle=False)
    print("nb elements", len(sub_dataset))
    if instruct:
        collate = SpeechToAllInferInstruct(processor)
    else:
        collate = SpeechToAllInfer(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=sub_dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate,
    )
    results = eval_speech_to_text(
        model=model,
        processor=processor,
        dataloader=dataloader,
        device=device
    )
    print(results)
