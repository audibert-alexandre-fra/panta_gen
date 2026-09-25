from pathlib import Path
from termios import tcflow

import torch

from panta_gen.model.model import PantaMultiModal, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import  build_dataloader, build_dataloader_ft_speech, build_dataset, build_sub_batch, display_gpu_info, display_string_log, eval_steps, get_available_device, get_dtype, set_seed
import logging
import torch
import mlflow
import logging
from time import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log", mode="w"),  # "w" = overwrite
        logging.StreamHandler()  # console
    ]
)

audio_token =  torch.tensor([1655, 2544, 3770, 3799,  550, 2527,  242,  936, 3704, 1147,  155, 3440,
          741, 3384, 3314, 2585, 2299, 3382, 1721, 2559,  647, 2129, 3832, 3460,
          325,  828, 3554,  448,  546, 3589,  145, 3764])

def trainer(config: dict) -> None:
    # Set seed
    set_seed(config["training"]["seed"])
    current_path = Path(".").resolve().parent
    device = get_available_device()
    audio_token.to(device) # set audio token to great device
    display_string_log(f" Device use: {device}")
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device=device),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]
    )
    display_string_log("Create dataset")
    dataset_training, dataset_val = build_dataset(config_datasets=config["datasets"], current_path=current_path)
    display_string_log(f"Dataset training: {dataset_training}")
    dataloader_train, dataloader_val, sampler_training = build_dataloader_ft_speech(
        dataset_training=dataset_training,
        dataset_val=dataset_val,
        processor=processor,
        config=config,
        rank=0,
        world_size=1,
        audio_token=audio_token
    )
    display_string_log(f"Modality info {dataset_training.modality_ratio()}")
    display_string_log(f"Build config Model")
    config_model = build_config_model(config=config, processor=processor)
    display_string_log("Build Model")
    path_to_load = str(current_path/ "pre_trained_weights" / "test_panta_multimodal")
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True)
    if not config["training"]["init_model"]["from_scratch"]:
        display_string_log(f"Load model with pre-trained weigths from original model")
        model.init_from_pretrained(
            name_text_model=config["model"]["text_model"]["name"],
            name_audio_model=config["model"]["audio_model"]["name"]
        )
    else:
        display_string_log("Initialize model from scratch")
    if config["training"]["init_model"]["path"] is not None:
        display_string_log(f"Load model with pre-trained weigths from {config['training']['init_model']['path']}")
        model.load_model_safetensors(name_to_load=config["training"]["init_model"]["path"])
    else:
        display_string_log("Not use our previous checkpoints")
    display_string_log(" Logging model info")
    model.log_nb_param_model()
    bfloat16_training = torch.cuda.is_bf16_supported()
    # Master weights stay in fp32 (optimizer updates of ~lr are lost in bf16), the compute is done in bf16 (autocast)
    model.to(device=device, dtype=torch.float32)
    display_string_log(f"Build optimizers and schedulers")
    optimizers, schedulers = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)
    model.manage_grad(training_type=config["training"]["training_type"])
    display_string_log(" The training will be in bf16 (autocast, fp32 master weights)" if bfloat16_training else " The training will be in fp32")
    display_string_log(f"==== Training ====")
    # Gradient accumulation: To avoid error, accumulate gradients will be done inside the batch, i.e the batch will be decomposed into sub batchs
    # implicite constraintes: batch size should be multiple of gradient_accumulation_steps
    assert config["training"]["batch_size"] % config["training"]["gradient_accumulation_steps"] == 0
    sub_batch_size = config["training"]["batch_size"] // config["training"]["gradient_accumulation_steps"]
    epochs = 0
    steps = 0
    mlflow.set_experiment(config["training"]["experiment_name"])
    model.train()
    with mlflow.start_run(run_name=config["training"]["run_name"]):
        while steps < config["training"]["nb_steps"]:
            epochs += 1
            sampler_training.set_epoch(epochs)
            for batch in dataloader_train:
                task = batch.pop("task") # get the task
                for optimizer in optimizers[task]:
                    optimizer.zero_grad() # set the gradient optimizer to zeros
                batch = {k: v.to(device) for k, v in batch.items()}
                for sub_batch in build_sub_batch(total_batch_size=config["training"]["batch_size"], sub_batch_size=sub_batch_size, batch=batch, task=task, config=config_model, nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]):
                    if bfloat16_training:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                            loss = output.compute_loss(task=task, training_type=config["training"]["training_type"])
                    else:
                        output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                        loss = output.compute_loss(task=task, training_type=config["training"]["training_type"])
                    # Correct gradient scaling for accumulation
                    (loss / config["training"]["gradient_accumulation_steps"]).backward()
                for optimizer in optimizers[task]:
                    optimizer.step()
                    optimizer.zero_grad()
                for scheduler in schedulers[task]:
                    scheduler.step()
                if config["training"]["log_training_steps"]:
                    dict_log = {}
                    dict_output = output.to_dict()
                    for k, v in dict_output.items():
                        if k != "nb_tasks":
                            dict_log["training_" + task.value.name + "_" + k] = v.detach().cpu().float().item()
                    print(f"Step {steps}: {dict_log}")
                    mlflow.log_metrics(dict_log, step=steps)
                # Stop Training
                if steps >= config["training"]["nb_steps"]:
                    break
                # Evaluate model
                if steps % config["training"]["steps_evaluate_model"] == 0:
                    dict_metric = eval_steps(model=model, dataloader_val=dataloader_val, device=device, config=config)
                    mlflow.log_metrics(dict_metric, step=steps)
                if steps % config["training"]["steps_save_model"] == 0 and steps != 0:
                    model.save_model_safetensors(name_to_save=Path(__file__).resolve().parent/ "checkpoints" / (config["training"]["run_name"] + "_step_" + str(steps)))
                steps += 1
        display_string_log("End of training")
        model.save_model_safetensors(name_to_save=Path(__file__).resolve().parent/ "checkpoints" / config["training"]["run_name"])
        dict_metric = eval_steps(model=model, dataloader_val=dataloader_val, device=device, config=config)
        mlflow.log_metrics(dict_metric, step=steps + 1)


if __name__ == '__main__':
    config = read_config(Path("/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/config/config_ft_nadine.yaml"))
    display_gpu_info()
    trainer(config=config)

