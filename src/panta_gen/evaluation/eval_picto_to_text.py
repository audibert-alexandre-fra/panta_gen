""" Evaluation for Picto to Text"""
import os
from pathlib import Path
import shutil
from networkx import display
import numpy as np
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, PictoToAllInferTranscribe, SpeechToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.evaluation.build_display_text_picto import create_pdf_picto_text_results
from panta_gen.evaluation.eval_speech_to_text import build_model
from panta_gen.evaluation.metrics import evaluate_text_generation
from panta_gen.evaluation.utils import build_model_instruct
from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device
import logging
from tqdm import tqdm


NB_VISUALISATION = 100
def eval_picto_to_text(
        model: nn.Module,
        processor: PantaProcessor,
        dataloader,
        device="cpu",
        display: bool=True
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
    model.to(device)
    all_generated = []
    all_ground_truth = []
    all_picto_path = []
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
        all_picto_path.extend(ground_truth.get("pictos_path_input", ground_truth.get("pictos_path")))

    
    if display:
        current_path = Path(__file__).resolve().parent
        fodler_ground_true = "pred_pict_for_text"
        if os.path.exists(fodler_ground_true):
            shutil.rmtree(fodler_ground_true)
        os.makedirs(fodler_ground_true, exist_ok=True)
        logging.info(f" ground true {all_ground_truth[0]}")
        logging.info(f" generated {all_generated[0]}")
        output_json = []
        for index, (text_groud_true, text_pred, pictos) in enumerate(zip(all_ground_truth, all_generated, all_picto_path)):
            single_output = {}
            score =  evaluate_text_generation(ground_true=[text_groud_true], generated=[text_pred])
            path_to_save_true = current_path / fodler_ground_true / f"{index}.png"
            save_concatenated_image(path_list=pictos, path_to_save=path_to_save_true, path_to_picto=processor.image_processor.path_to_picto)
            single_output["text_groud_true"] = text_groud_true
            single_output["score"] = score
            single_output["picto_path"] = path_to_save_true
            single_output["text_pred"] = text_pred
            output_json.append(single_output)
        create_pdf_picto_text_results(data=[single_output for index, single_output in enumerate(output_json) if index < NB_VISUALISATION])
    logging.info(f"Generated {len(all_generated)} samples")
    logging.info(f" ground true {all_ground_truth[0]}")
    logging.info(f" generated {all_generated[0]}")
    return evaluate_text_generation(ground_true=all_ground_truth, generated=all_generated)




if __name__ == '__main__':
    name_config = "config_picto_instruct.yaml"
    checkpoint_name = "pantagruel_v1"
    dataset_name = "gold_label.json"
    max_nb_exemples = 100
    instruct = True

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
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"],
    ) # Panta processor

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
        / "process_data_training"
        / f"{dataset_name}"
    ) # Path to the dataset

    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.PICTO2TEXT,
    ) # Task is pcto to text
    if instruct:
        collate = PictoToAllInferTranscribe(processor)
    else:
        collate = PictoToaAllInfer(processor) # Collate is Picto to all because only picto as input
    print("warning sub sample only !")
    sub = dataset.split_dataset(max_nb_exemples)
    dataloader = torch.utils.data.DataLoader(
        dataset=sub,
        batch_size=4,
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
