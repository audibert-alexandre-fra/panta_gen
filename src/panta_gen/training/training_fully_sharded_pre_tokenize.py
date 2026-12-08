import argparse
from pathlib import Path

import torch

from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.training.utils import  build_dataloader_pre_tokenize, build_datasets_pre_tokenize, build_sub_batch, clip_grad_norm_per_optimizer, display_learning_rate, eval_steps, get_dtype, set_seed
import logging
import torch
import mlflow
import logging
from time import time
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from safetensors.torch import save_file
from panta_gen.training.utils_multi_gpu import display_string_log_multi_gpu, setup_ddp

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

def shard_model(model: PantaMultiModal, bfloat16_training: bool) -> PantaMultiModal:
    """ Shard the model with FSDP2 (one FSDP unit per transformer layer, then per sub-model, then the root).

    Warning: the optimizers must be built after this function, since fully_shard replaces the parameters by DTensor.
    """
    # The sharded (master) parameters stay in fp32, they are only gathered in bf16 for the forward/backward (temporary copy).
    # reduce_dtype=fp32: the gradients are reduce-scattered between the ranks in fp32 (with None they would be in bf16).
    # Consequence: set_requires_gradient_sync(False) must NOT be used for the gradient accumulation, with a reduce_dtype
    # different from param_dtype it crashes on a FSDP unit whose forward never ran yet (torch 2.10, e.g. vision_tower when
    # the first steps are text tasks): the gradients are synced at every sub batch and accumulated in the fp32 sharded grads.
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if bfloat16_training else torch.float32, reduce_dtype=torch.float32)
    # LLM
    for layer in model.text_model.language_model.layers:
        fully_shard(layer, mp_policy=mp_policy)
    # Picto encoder (frozen)
    fully_shard(model.text_model.vision_tower, mp_policy=mp_policy)
    # Speech encoder (frozen, as its adapter which stays in the root unit)
    for layer in model.text_model.audio_encoder.layers:
        fully_shard(layer, mp_policy=mp_policy)
    fully_shard(model.text_model.audio_encoder, mp_policy=mp_policy)
    # Decoders: the tied embed_tokens / lm_head stay in the same unit (the ArDecoder)
    for decoder in (model.decoder_audio, model.decoder_picto):
        for layer in decoder.model.layers:
            fully_shard(layer, mp_policy=mp_policy)
        fully_shard(decoder, mp_policy=mp_policy)
    # Root: embed_tokens, norm and lm_head of the llm, projector, pooling image and audio adapter
    fully_shard(model, mp_policy=mp_policy)
    return model

def save_model_fsdp(model: PantaMultiModal, name_to_save: str | Path, is_main_process: bool, dtype: torch.dtype = torch.float32) -> None:
    """ Gather the full (unsharded) state dict on cpu and save it on rank 0, same format as save_model_safetensors.
    Floating point tensors are cast to dtype (fp32 by default: the checkpoints keep the fp32 master weights, only the final model is exported in bf16).

    Collective: every rank must call it.
    """
    state_dict = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if is_main_process:
        # Tied weights (lm_head <-> embed_tokens of the decoders) share the same tensor, safetensors refuses shared
        # tensors: we only keep embed_tokens, lm_head is re-tied at loading (load_model_safetensors is not strict).
        for key in model._tied_weights_keys:
            state_dict.pop(key, None)
        save_file({k: (v.to(dtype) if v.is_floating_point() else v).contiguous() for k, v in state_dict.items()}, f"{name_to_save}.safetensors")
    del state_dict
    dist.barrier()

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
    bfloat16_training = torch.cuda.is_bf16_supported()
    # Master weights stay in fp32 (optimizer updates of ~lr are lost in bf16), the compute is done in bf16 (FSDP MixedPrecisionPolicy + autocast)
    model.to(device=local_device, dtype=torch.float32)
    display_string_log_multi_gpu(f"Model moved to {local_device} with dtype {model.dtype}", rank=rank)
    # Remove useless grad
    model.manage_grad(training_type=config["training"]["training_type"], tasks_list=dataset_training.tasks())
    # model.text_model.language_model.gradient_checkpointing_enable()
    model.decoder_audio.model.gradient_checkpointing_enable()
    model.decoder_picto.model.gradient_checkpointing_enable()
    if is_main_process:
        model.log_nb_param_model()
        model.log_nb_trainable_param_model()
    ### Shard the model (FSDP2), the optimizers must be built after ###
    display_string_log_multi_gpu(" Shard model (FSDP2)", rank=rank)
    model = shard_model(model, bfloat16_training=bfloat16_training)
    optimizers, schedulers = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)
    epochs = 0
    steps = 0
    epochs_training_steps = None
    # Init sampler
    sampler_training.set_epoch(epochs, starting_steps=epochs_training_steps)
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
    # Evaluation of the initial model (step 0, before any update): reference point for every metric
    dict_metric_eval = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config, add_suffix="eval")
    dict_metric_train = eval_steps(model=model, dataloader_val=dataloader_eval_train, device=local_device, config=config, add_suffix="train")
    if is_main_process:
        mlflow.log_metrics({**dict_metric_eval, **dict_metric_train}, step=0)
    dist.barrier()
    # Logged step = number of updates done (1 after the first optimizer step), same as the multitask script
    while steps < config["training"]["nb_steps"]:
        for batch in dataloader_train:
            # The sampler gives the same task to every rank at each step: all ranks go through the same FSDP units
            # (e.g. the llm is under no_grad on every rank for TEXT2PICTO/TEXT2SPEECH), otherwise the collectives hang.
            task = batch.pop("task") # get the task
            for optimizer in optimizers[task]:
                optimizer.zero_grad(set_to_none=True) # set the gradient optimizer to None
            batch = {k: v.to(device=local_device) for k, v in batch.items()}
            sub_batches = build_sub_batch(total_batch_size=config["training"]["batch_size"], sub_batch_size=sub_batch_size, batch=batch, task=task, config=model.config, nb_tokens_per_picto=processor.nb_tokens_per_picto)
            sum_losses = {}
            for sub_batch in sub_batches:
                # No set_requires_gradient_sync(False) here (see shard_model): each sub batch reduce-scatters its gradients
                # in fp32, they are accumulated in the fp32 sharded grads (instead of bf16 unsharded grads)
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
                        sum_losses[k] = sum_losses.get(k, 0.0) + v.detach().float()
                del output
                del loss
            # One clipping per optimizer (= per trained module), not a global norm over the whole model
            grad_norms = clip_grad_norm_per_optimizer(optimizers[task], max_norm=float(config["training"]["gradient_clip"]))
            for optimizer in optimizers[task]:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers[task]:
                scheduler.step()
            if config["training"]["log_training_steps"]:
                # Average of the losses over the sub batches and over all ranks (collective: every rank must call it)
                dict_log = {}
                for k, v in sum_losses.items():
                    v = v / len(sub_batches)
                    dist.all_reduce(v, op=dist.ReduceOp.AVG)
                    dict_log["training_" + task.value.name + "_" + k] = v.item()
                # The norms are already reduced over the ranks (same value on every rank), index = same as the lr logs
                for index, grad_norm in enumerate(grad_norms):
                    dict_log["training_" + task.value.name + "_grad_norm_" + str(index)] = grad_norm.item()
                if is_main_process:
                    mlflow.log_metrics(dict_log, step=steps + 1)
                    print(dict_log)
            # Stop Training
            if steps >= config["training"]["nb_steps"]:# To remove
                break
            # Evaluate model: every rank runs the evaluation (FSDP needs all ranks for the all-gather), only rank 0 logs
            # (steps + 1 updates are done at this point: step 0 is evaluated before the loop)
            if (steps + 1) % config["training"]["steps_evaluate_model"] == 0:
                dict_metric_eval = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config, add_suffix="eval")
                dict_metric_train = eval_steps(model=model, dataloader_val=dataloader_eval_train, device=local_device, config=config, add_suffix="train")
                if is_main_process:
                    learning_rate = display_learning_rate(dict_optimizers=optimizers)
                    dict_metric = {**dict_metric_eval, **dict_metric_train, **learning_rate}
                    mlflow.log_metrics(dict_metric, step=steps + 1)
            if (steps + 1) % config["training"]["steps_save_model"] == 0:
                save_model_fsdp(model=model, name_to_save=folder_to_save/ (config["training"]["run_name"] + "_step_" + str(steps + 1)), is_main_process=is_main_process)
            dist.barrier()
            steps += 1
            epochs_training_steps += 1
        epochs += 1
        epochs_training_steps = 0
        sampler_training.set_epoch(epochs, starting_steps=None)

    display_string_log_multi_gpu("End of training", rank=rank)
    save_model_fsdp(model=model, name_to_save=folder_to_save / config["training"]["run_name"], is_main_process=is_main_process)
    dict_metric = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config)
    if is_main_process:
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
