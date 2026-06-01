import os
from pathlib import Path
import shutil
from torch import nn
import torch 
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import Text2PictoInstruct, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.utils import save_json
from panta_gen.evaluation.build_display_picto import create_pdf_vertical_images
from panta_gen.evaluation.eval_speech_to_text import build_model
from panta_gen.evaluation.metrics import evaluate_picto_generation
from panta_gen.evaluation.utils import build_model_instruct
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image
from panta_gen.read_config import read_config
from panta_gen.training.utils import get_available_device

import logging
from tqdm import tqdm


def preprocess(list_picto = list[list[str | int]]) -> list[list[str]]:
    """ This prepocess function is used to normalize picto representation

    Args:
        list_picto (_type_, optional): List of list of picto. Defaults to list[list[str  |  int]].

    Returns:
        list[list[str]]: List of list of picto with str and .png
    """
    return [
        [str(single_picto) if str(single_picto).endswith(".png")
         else str(single_picto) + ".png"
         for single_picto in pictos]
         for pictos in list_picto 
    ]

NB_VISUALISATION = 30

def eval_text_to_picto(
        model: nn.Module,
        processor: PantaProcessor,
        dataloader,
        device="cpu",
        display=False
    ) -> dict[str, float]:
    """ Eval picto text to picto

    Args:
        model (nn.Module): nn.Module should be PantaModel
        processor (PantaProcessor): panta Processor
        dataloader (_type_): Dataloader
        device (str, optional): device to use. Defaults to "cpu".
        display (bool, optional): if we want to build pdf for display results. Defaults to False.

    Returns:
        dict[str, float]: Metrics with associted score
    """
    model.eval()
    all_generated = []
    all_ground_truth = []
    all_text = []
    for index, (data, ground_truth) in tqdm(enumerate(dataloader)):
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        output = model.generate(
            **data,
            processor=processor,
            output_picto=True,
            output_speech=False,
        )
        all_generated.extend(
            processor.decode_picto(
                output["picto"],
                remove_special_token=True
            )
        )
        all_ground_truth.extend(
            ground_truth["pictos_path"],
        )
        all_text.extend(ground_truth["text"])
    all_generated = preprocess(all_generated)
    all_ground_truth = preprocess(all_ground_truth)
    if display :
        output_id_save = []
        current_path = Path(__file__).resolve().parent
        folder_pred = "pred_picto"
        fodler_ground_true = "picto_ground_truth"
        if os.path.exists(folder_pred):
            shutil.rmtree(folder_pred)
        if os.path.exists(fodler_ground_true):
            shutil.rmtree(fodler_ground_true)
        os.makedirs(folder_pred, exist_ok=True)
        os.makedirs(fodler_ground_true, exist_ok=True)
        output_json = []
        for index, (ground_true, pred, text) in enumerate(zip(all_ground_truth, all_generated, all_text)):
            single_output = {}
            single_ouput_id_save = {}
            score =  evaluate_picto_generation(ground_true=[ground_true], generated=[pred])
            path_to_save_true = current_path / fodler_ground_true / f"{index}.png"
            path_to_save_pred = current_path / folder_pred / f"{index}.png"
            save_concatenated_image(path_list=ground_true, path_to_save=path_to_save_true, path_to_picto=processor.image_processor.path_to_picto)
            save_concatenated_image(path_list=pred, path_to_save=path_to_save_pred, path_to_picto=processor.image_processor.path_to_picto)
            single_output["text"] = text
            single_output["score"] = score
            single_output["pred"] = path_to_save_pred
            single_output["ground_true"] = path_to_save_true
            single_ouput_id_save["text"] = text
            single_ouput_id_save["pred"] = pred
            single_ouput_id_save["ground_true"] = ground_true            
            output_json.append(single_output)
            output_id_save.append(single_ouput_id_save)
        create_pdf_vertical_images([single_output for index, single_output in enumerate(output_json) if index < NB_VISUALISATION])
        save_json(path="data_display_id.json", data=output_id_save)
    logging.info(f"Generated {len(all_generated)} samples")
    print(all_ground_truth)
    print("=====")
    print(all_generated)
    return evaluate_picto_generation(ground_true=all_ground_truth, generated=all_generated)



if __name__ == '__main__':
    name_config = "config_picto_instruct.yaml"
    checkpoint_name = "text_to_picto_instuct_step_60000"
    dataset_name =  "data_procssed.json"
    max_nb_exemples = 40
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
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"],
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

    model.to(device)
    json_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "process_data_training"
        / dataset_name
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2PICTO,
    )
    if instruct:
        collate = Text2PictoInstruct(processor)
    else:
        collate = TextToAllInfer(processor)
    print("warning sub sample only !")
    sub = dataset.split_dataset(max_nb_exemples)
    dataloader = torch.utils.data.DataLoader(
        dataset=sub,
        batch_size=4,
        shuffle=False,
        collate_fn=collate,
    )
    results = eval_text_to_picto(model=model, processor=processor, dataloader=dataloader, device=device, display=True)
    print(results)
