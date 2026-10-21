from pathlib import Path
from termios import tcflow

import torch

from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import  build_dataloader, build_dataset, build_sub_batch, display_gpu_info, display_string_log, eval_steps, get_available_device, get_dtype, set_seed
import logging
import torch
import mlflow
import logging
from time import time

from panta_gen.training.utils_multi_gpu import load_optimizers_and_steps, save_optimizers_and_steps

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log", mode="w"),  # "w" = overwrite
        logging.StreamHandler()  # console
    ]
)

def trainer(config: dict) -> None:
    # Set seed
    set_seed(config["training"]["seed"])
    current_path = Path(".").resolve().parent
    device = get_available_device()
    display_string_log(f" Device use: {device}")
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    display_string_log("Create dataset")
    dataset_training, dataset_val = build_dataset(config_datasets=config["datasets"], current_path=current_path)
    display_string_log(f"Dataset training: {dataset_training}")
    dataloader_train, dataloader_val, sampler_training = build_dataloader(
        dataset_training=dataset_training,
        dataset_val=dataset_val,
        processor=processor,
        config=config,
        rank=0,
        world_size=1
    )
    display_string_log(f"Modality info {dataset_training.modality_ratio()}")
    display_string_log(f"Build config Model")
    config_model = build_config_model(config=config, processor=processor)
    display_string_log("Build Model")
    model = PantaMultiModal(config_model)
    optimizers, schedulers = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)
    display_string_log("Initialize model from scratch")
    folder_to_save = Path(__file__).resolve().parent/ "checkpoints"
    # steps = 5
    # epochs = 1
    # epochs_training_steps = 1
    # model.save_model_safetensors(name_to_save=folder_to_save/ (config["training"]["run_name"] + "_step_" + str(steps)))
    # save_optimizers_and_steps(optimizers=optimizers,
    #                             steps=steps + 1,
    #                             epochs=epochs,
    #                             epochs_training_steps=epochs_training_steps + 1,
    #                             checkpoint_path=folder_to_save/ (config["training"]["run_name"] + "_step_" + str(steps) + ".pt"))
    # load
    model.load_model_safetensors(name=str(folder_to_save / config["training"]["init_model"]["name"]))
    optimizers, steps, epochs_training_steps, epochs = load_optimizers_and_steps(str( folder_to_save /config["training"]["init_model"]["name"] + ".pt"), optimizers)
    print(optimizers, steps, epochs_training_steps, epochs)
    for scheduler in schedulers:
        scheduler.step(steps)
    sampler_training.set_epoch(epochs, epochs_training_steps)


if __name__ == '__main__':
    config = read_config(Path("/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/config/config_test_multi_gpu.yaml"))
    display_gpu_info()
    trainer(config=config)