from collections import defaultdict
import argparse
import contextlib
from pathlib import Path

import torch

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from torch.nn.parallel import DistributedDataParallel as DDP
from panta_gen.read_config import read_config
from panta_gen.training.utils import  build_dataloader_pre_tokenize, build_datasets_pre_tokenize, build_sub_batch, display_learning_rate, eval_steps, get_dtype, set_seed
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
        logging.FileHandler("training_mutli_gpu_pretokenzie.log", mode="w"),  # "w" = overwrite
        logging.StreamHandler()  # console
    ]
)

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
        picto_input_mode=config["model"].get("picto_input_mode", "latent")
    )
    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    dataset_training, dataset_val, dataset_eval_train = build_datasets_pre_tokenize(config_datasets=config["datasets"], current_path=current_path)
    display_string_log_multi_gpu(f" Device use: {local_device}", rank=rank)
    dataloader_train, dataloader_val, dataloader_eval_train, sampler_training = build_dataloader_pre_tokenize(
        dataset_training=dataset_training,
        dataset_val=dataset_val,
        dataset_eval_train=dataset_eval_train,
        processor=processor,
        config=config,
        rank=rank,
        world_size=world_size
    )

    ### Build the model ###
    display_string_log_multi_gpu(f"Modality info {dataset_training.modality_ratio()}", rank=rank)
    display_string_log_multi_gpu(f"Build config Model", rank=rank)
    display_string_log_multi_gpu("Build Model", rank=rank)
    path_to_load = str(current_path.parent / "pre_trained_weights" / config["training"]["training_load_init"])
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True, torch_dtype=torch.float32)
    display_string_log_multi_gpu(f"Model loaded from {path_to_load}, dtype of the model {model.dtype}", rank=rank)
    display_string_log_multi_gpu(" Logging model info", rank=rank)
    if config["training"]["init_model"]["name"] is not None:
        display_string_log_multi_gpu(f"Load model with pre-trained weigths from {config['training']['init_model']['name']}", rank=rank)
        model.load_model_safetensors(name_to_load=str(folder_to_save / config["training"]["init_model"]["name"]))
    else:
        display_string_log_multi_gpu("Not use our previous checkpoints", rank=rank)
    # Record how input pictograms are given to the LLM, so saved checkpoints know which processor to use
    model.config.picto_input_mode = processor.picto_input_mode
    display_string_log_multi_gpu(f"Picto input mode: {processor.picto_input_mode}", rank=rank)
    bfloat16_training = torch.cuda.is_bf16_supported()
    # Master weights stay in fp32 (optimizer updates of ~lr are lost in bf16), the compute is done in bf16 (autocast)
    model.to(device=local_device, dtype=torch.float32)
    display_string_log_multi_gpu(f"Model moved to {local_device} with dtype {model.dtype}", rank=rank)
    # Remove useless grad
    model.manage_grad(training_type=config["training"]["training_type"], tasks_list=dataset_training.tasks())
    if bfloat16_training:
        # Only the trainable params need fp32 master weights: frozen params (e.g. the llm) are kept in bf16,
        # otherwise they cost twice the memory and autocast saves an extra bf16 copy of them for the backward
        for param in model.parameters():
            if not param.requires_grad:
                param.data = param.data.to(torch.bfloat16)
    optimizers, schedulers = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)
    model.set_attn()
    # model.text_model.language_model.gradient_checkpointing_enable()
    model.decoder_audio.model.gradient_checkpointing_enable()
    model.decoder_picto.model.gradient_checkpointing_enable()
    epochs = 0
    steps = 0
    epochs_training_steps = None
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
    if is_main_process:
        model.log_nb_param_model()
        model.log_nb_trainable_param_model()
    if not config["training"]["single_task"]:
        display_string_log_multi_gpu(f" DDP multi task", rank=rank)
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            skip_all_reduce_unused_params=True
        )
    else:
        display_string_log_multi_gpu(f" DDP single task", rank=rank)
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            skip_all_reduce_unused_params=True,
            static_graph=True
        )
    ### Training ###
    display_string_log_multi_gpu(" The training will be in bf16 (fp32 master weights)" if bfloat16_training else " The training will be in fp32", rank=rank)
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
            sub_batches = build_sub_batch(total_batch_size=config["training"]["batch_size"], sub_batch_size=sub_batch_size, batch=batch, task=task, config=model.module.config, nb_tokens_per_picto=processor.nb_tokens_per_picto)
            sum_metrics = defaultdict(float) # metrics summed over the sub batches, logged as a mean
            for i, sub_batch in enumerate(sub_batches):
                is_last = (i == len(sub_batches) - 1)
                # no_sync sur tous sauf le dernier
                context = contextlib.nullcontext() if is_last else model.no_sync()
                with context:
                    if bfloat16_training:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                            loss = output.compute_loss(task=task, training_type=config["training"]["training_type"])
                    else:
                        output = model(**sub_batch, training_type=config["training"]["training_type"], task=task)
                        loss = output.compute_loss(task=task, training_type=config["training"]["training_type"])
                    # Correct gradient scaling for accumulation
                    (loss / config["training"]["gradient_accumulation_steps"]).backward()
                    for k, v in output.to_dict().items():
                        if k != "nb_tasks":
                            sum_metrics[k] += v.detach().float() # no .item(): avoid a GPU sync per sub batch
                    del output
                    del loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config["training"]["gradient_clip"]))
            for optimizer in optimizers[task]:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers[task]:
                scheduler.step()
            if config["training"]["log_training_steps"] and is_main_process:
                dict_log = {"training_" + task.value.name + "_" + k: (v / len(sub_batches)).item() for k, v in sum_metrics.items()}
                mlflow.log_metrics(dict_log, step=steps)
                print(dict_log)
            # Stop Training
            if steps >= config["training"]["nb_steps"]:# To remove
                break
            # Evaluate model
            if steps % config["training"]["steps_evaluate_model"] == 0:
                if is_main_process:
                    dict_metric_eval = eval_steps(model=model.module, dataloader_val=dataloader_val, device=local_device, config=config, add_suffix="eval")
                dist.barrier()
                if is_main_process:
                    dict_metric_train = eval_steps(model=model.module, dataloader_val=dataloader_eval_train, device=local_device, config=config, add_suffix="train")
                    learning_rate = display_learning_rate(dict_optimizers=optimizers)
                    dict_metric = {**dict_metric_eval, **dict_metric_train, **learning_rate}
                    mlflow.log_metrics(dict_metric, step=steps)
                dist.barrier()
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


if __name__ == '__main__':
    ###### Setup the Data ######
    parser = argparse.ArgumentParser(description="Name of config")
    parser.add_argument(
        "config_name",
        type=str,
    )
    args = parser.parse_args()
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path.parent / "config" / args.config_name)
    trainer_dpp(config=config)
