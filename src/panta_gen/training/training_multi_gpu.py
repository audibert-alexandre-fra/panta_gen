import contextlib
from pathlib import Path

import torch

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from torch.nn.parallel import DistributedDataParallel as DDP
from panta_gen.read_config import read_config
from panta_gen.training.utils import  build_dataloader, build_dataset, build_sub_batch, display_gpu_info, eval_steps, get_dtype, set_seed
import logging
import torch
import mlflow
import logging
from time import time
import torch.distributed as dist
from panta_gen.training.utils_multi_gpu import display_string_log_multi_gpu, load_optimizers_and_steps, save_optimizers_and_steps, setup_ddp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log", mode="w"),  # "w" = overwrite
        logging.StreamHandler()  # console
    ]
)


import torch
import logging

def log_gpu_state(rank: int, step: str = "") -> None:
    if not torch.cuda.is_available():
        logging.info(f"[rank {rank}] No GPU available")
        return
    
    allocated = torch.cuda.memory_allocated(rank) / 1e9
    reserved  = torch.cuda.memory_reserved(rank) / 1e9
    total     = torch.cuda.get_device_properties(rank).total_memory / 1e9
    free      = total - reserved
    peak      = torch.cuda.max_memory_allocated(rank) / 1e9
    
    logging.info(
        f"[rank {rank}]{f' [{step}]' if step else ''} "
        f"alloué: {allocated:.2f} GB | "
        f"pic: {peak:.2f} GB | "
        f"réservé: {reserved:.2f} GB | "
        f"libre: {free:.2f} GB | "
        f"total: {total:.2f} GB"
    )
    
    torch.cuda.reset_peak_memory_stats(rank)

folder_to_save = Path(__file__).resolve().parent/ "checkpoints"

def trainer_dpp(config: dict) -> None:
    ### Initilize the distributed environment ###
    local_device, rank, world_size, local_rank, is_main_process = setup_ddp(type_ddp=config["training"]["type_ddp"])
    set_seed(config["training"]["seed"])
    display_string_log_multi_gpu(f"Nb gpu: {world_size}", rank=rank)


    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    dataset_training, dataset_val = build_dataset(config_datasets=config["datasets"], current_path=current_path)
    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    dataloader_train, dataloader_val, sampler_training = build_dataloader(
        dataset_training=dataset_training,
        dataset_val=dataset_val,
        processor=processor,
        config=config,
        rank=rank,
        world_size=world_size
    )

    ### Build the model ###
    display_string_log_multi_gpu(f"Modality info {dataset_training.modality_ratio()}", rank=rank)
    display_string_log_multi_gpu(f"Build config Model", rank=rank)
    display_string_log_multi_gpu("Build Model", rank=rank)
    path_to_load = str(current_path.parent / "pre_trained_weights" / "test_panta_multimodal")
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True)
    if not config["training"]["init_model"]["from_scratch"]:
        display_string_log_multi_gpu(f"Load model with pre-trained weigths from original model", rank=rank)
        model.init_from_pretrained(
            name_text_model=config["model"]["text_model"]["name"],
            name_audio_model=config["model"]["audio_model"]["name"]
        )
    else:
        display_string_log_multi_gpu("Initialize model from scratch", rank=rank)

    # Load model
    if config["training"]["init_model"]["name"] is not None:
        display_string_log_multi_gpu(f"Load model with pre-trained weigths from {config['training']['init_model']['name']}", rank=rank)
        model.load_model_safetensors(name_to_load=str(folder_to_save / config["training"]["init_model"]["name"]))
    else:
        display_string_log_multi_gpu("Not use our previous checkpoints", rank=rank)
    display_string_log_multi_gpu(" Logging model info", rank=rank)
    bfloat16_training = torch.cuda.is_bf16_supported()
    # Master weights stay in fp32 (optimizer updates of ~lr are lost in bf16), the compute is done in bf16 (autocast)
    model.to(device=local_device, dtype=torch.float32)


    optimizers, schedulers = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)
    epochs = 0
    steps = 0
    epochs_training_steps = None
    if is_main_process:
        model.log_nb_param_model()
    
    # Continue training
    if config['training']["continue_training"]:
        display_string_log_multi_gpu(f"Continue training from {config['training']['init_model']['name']}", rank=rank)
        if config["training"]["init_model"]["name"] is None:
            raise ValueError("You need to provide a path to the model to continue training")
        optimizers, schedulers, steps, epochs_training_steps, epochs = load_optimizers_and_steps(
            checkpoint_path=str(folder_to_save /(config["training"]["init_model"]["name"] + ".pt")),
            optimizers=optimizers,
            schedulers=schedulers
        )

    # Init sampler
    sampler_training.set_epoch(epochs, starting_steps=epochs_training_steps)
    # Wrapper DDP:
    # Remove useless grad
    model.manage_grad(training_type=config["training"]["training_type"])
    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=True
    )

    ### Training ###
    display_string_log_multi_gpu(" The training will be in bf16 (autocast, fp32 master weights)" if bfloat16_training else " The training will be in fp32", rank=rank)
    display_string_log_multi_gpu(f"==== Training ====", rank=rank)
    # Gradient accumulation: To avoid error, accumulate gradients will be done inside the batch, i.e the batch will be decomposed into sub batchs
    # implicite constraintes: batch size should be multiple of gradient_accumulation_steps
    assert config["training"]["batch_size"] % config["training"]["gradient_accumulation_steps"] == 0
    sub_batch_size = config["training"]["batch_size"] // config["training"]["gradient_accumulation_steps"]
    if is_main_process:
        mlflow.set_experiment(config["training"]["experiment_name"])
        mlflow.start_run(run_name=config["training"]["run_name"])
        mlflow.log_dict(config, "config.json")
    model.train()


    # Avant la boucle principale
    dist.barrier() # Wait for all processes to reach this point

    if epochs_training_steps is None:
        epochs_training_steps = 0
    while steps < config["training"]["nb_steps"]:
        for batch in dataloader_train:
            task = batch.pop("task") # get the task
            for optimizer in optimizers[task]:
                optimizer.zero_grad() # set the gradient optimizer to zeros
            batch = {k: v.to(device=local_device) for k, v in batch.items()}
            sub_batches = build_sub_batch(total_batch_size=config["training"]["batch_size"], sub_batch_size=sub_batch_size, batch=batch, task=task, config=model.module.config)
            for i, sub_batch in enumerate(sub_batches):
                is_last = (i == len(sub_batches) - 1)
                # no_sync sur tous sauf le dernier
                context = contextlib.nullcontext() if is_last else model.no_sync()
                log_gpu_state(rank=rank, step=" Before forward")
                with context:
                    if bfloat16_training:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                            loss = output.compute_loss(task=task, training_type=config["training"]["training_type"])
                    else:
                        output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                        loss = output.compute_loss(task=task, training_type=config["training"]["training_type"])
                    # Correct gradient scaling for accumulation
                    log_gpu_state(rank=rank, step=" Before backward")
                    (loss / config["training"]["gradient_accumulation_steps"]).backward()
                    log_gpu_state(rank=rank, step=" After backward")
            for optimizer in optimizers[task]:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers[task]:
                scheduler.step()
            if config["training"]["log_training_steps"] and is_main_process:
                dict_log = {}
                dict_output = output.to_dict()
                for k, v in dict_output.items():
                    if k != "nb_tasks":
                        dict_log["training_" + task.value.name + "_" + k] = v.detach().cpu().float().item()
                print(dict_log)
                mlflow.log_metrics(dict_log, step=steps)
            # Stop Training
            if steps >= config["training"]["nb_steps"]:
                break
            # Evaluate model
            if steps % config["training"]["steps_evaluate_model"] == 0 and is_main_process:
                dict_metric = eval_steps(model=model.module, dataloader_val=dataloader_val, device=local_device, config=config)
                mlflow.log_metrics(dict_metric, step=steps)
            if steps % config["training"]["steps_save_model"] == 0 and steps != 0 and is_main_process:
                model.module.save_model_safetensors(name_to_save=folder_to_save/ (config["training"]["run_name"] + "_step_" + str(steps)))
                save_optimizers_and_steps(optimizers=optimizers,
                                            schedulers=schedulers,
                                            steps=steps + 1,
                                            epochs=epochs,
                                            epochs_training_steps=epochs_training_steps + 1,
                                            checkpoint_path=folder_to_save/ (config["training"]["run_name"] + "_step_" + str(steps) + ".pt"))
            dist.barrier()
            steps += 1
            epochs_training_steps += 1
        epochs += 1
        epochs_training_steps = 0
        sampler_training.set_epoch(epochs, starting_steps=None)

    if is_main_process:
        display_string_log_multi_gpu("End of training", rank=rank)
        model.module.save_model_safetensors(name_to_save=Path(__file__).resolve().parent/ "checkpoints" / config["training"]["run_name"])
        dict_metric = eval_steps(model=model.module, dataloader_val=dataloader_val, device=local_device, config=config)
        mlflow.log_metrics(dict_metric, step=steps + 1)
        mlflow.end_run()
    dist.barrier()
    dist.destroy_process_group()



import torch
import logging

def log_gpu_state(step: str = "") -> None:
    if not torch.cuda.is_available():
        logging.info("No GPU available")
        return
    
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1e9
        reserved  = torch.cuda.memory_reserved(i) / 1e9
        total     = torch.cuda.get_device_properties(i).total_memory / 1e9
        free      = total - reserved
        
        logging.info(
            f"[GPU {i}]{f' [{step}]' if step else ''} "
            f"alloué: {allocated:.2f} GB | "
            f"réservé: {reserved:.2f} GB | "
            f"libre: {free:.2f} GB | "
            f"total: {total:.2f} GB"
        )


if __name__ == '__main__':
    ###### Setup the Data ######
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path.parent / "config" / "test_config_multi_gpu_jean_zay.yaml")
    trainer_dpp(config=config)
