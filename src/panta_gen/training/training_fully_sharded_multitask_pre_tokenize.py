"""Multitask FSDP2 training on pre-tokenized datasets: every step contains all the tasks of the mix (see TODO_multitask_batch.md).

Training mode: config["training"]["training_type"] must be "full_model_multitask". It is routed to the same place as
"full_model" (manage_grad, forward, optimizers): the input encoders are fully frozen (picto: vision_tower,
multi_modal_projector, pooling_image (perceiver); speech: audio_encoder (Whisper), audio_adapter), the LLM and both
decoders (decoder_audio, decoder_picto) are trained, the LLM being under torch.no_grad for TEXT2PICTO and TEXT2SPEECH.

Training mode "full_model_multitask_detached": same as "full_model_multitask", plus the LLM embeddings and every LLM
layer up to the highest decoder branch (num_layers + max(nb_start_layer_audio_decoder, nb_start_layer_picto_decoder)
layers, e.g. 30 of 34 with -6 / -4) are frozen (PantaMultiModal.freeze_llm_shared_layers): no weight receives gradients
from different output modalities. Only the LLM layers above the highest branch, its final norm and lm_head (text loss)
and the decoders (their own loss) are trained.

config["training"]["train_input_adapters"] (default False): also train the input adapters (picto: multi_modal_projector,
pooling_image; speech: audio_adapter), the encoders (vision_tower, Whisper) stay frozen. Each adapter has its own lr:
learning_rate_adapter_audio / learning_rate_adapter_picto, both falling back to learning_rate_adapter.
"""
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
from panta_gen.training.utils_multitask import TaskStream, TaskWeights, build_dataloaders_train_per_task, nb_tasks_per_optimizer, ordered_tasks, scale_gradients, unique_in_order

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("training_fully_sharded_multitask_pretokenize.log", mode="w"),  # "w" = overwrite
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

def trainer_fsdp_multitask(config: dict) -> None:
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
    display_string_log_multi_gpu(f"Modality info {dataset_training.modality_ratio()}", rank=rank)
    display_string_log_multi_gpu(f"Build config Model", rank=rank)
    display_string_log_multi_gpu("Build Model", rank=rank)
    path_to_load = str(current_path.parent / "pre_trained_weights" / config["training"]["training_load_init"])
    model = PantaMultiModal.from_pretrained(path_to_load, local_files_only=True, torch_dtype=torch.float32)
    display_string_log_multi_gpu(f"Model loaded from {path_to_load}, dtype of the model {model.dtype}", rank=rank)
    display_string_log_multi_gpu(" Logging model info", rank=rank)
    bfloat16_training = torch.cuda.is_bf16_supported()
    # Master weights stay in fp32 (optimizer updates of ~lr are lost in bf16), the compute is done in bf16 (FSDP MixedPrecisionPolicy + autocast)
    model.to(device=local_device, dtype=torch.float32)
    display_string_log_multi_gpu(f"Model moved to {local_device} with dtype {model.dtype}", rank=rank)
    # Remove useless grad
    model.manage_grad(training_type=config["training"]["training_type"], tasks_list=dataset_training.tasks(),
                     train_input_adapters=config["training"].get("train_input_adapters", False))
    model.decoder_audio.model.gradient_checkpointing_enable()
    model.decoder_picto.model.gradient_checkpointing_enable()
    if is_main_process:
        model.log_nb_param_model()
        model.log_nb_trainable_param_model()
    ### Shard the model (FSDP2), the optimizers must be built after ###
    display_string_log_multi_gpu(" Shard model (FSDP2)", rank=rank)
    model = shard_model(model, bfloat16_training=bfloat16_training)
    # full_model_multitask: t_initial = nb_steps for every scheduler (every module is updated at every step)
    optimizers_tasks, schedulers_tasks = model.get_optimizers_and_schedulers(config=config, dataset_training=dataset_training)

    ### Data: one training DataLoader per task, the val / eval_train loaders stay mono-task (old sampler) ###
    tasks = ordered_tasks(dataset_training) # fixed order, identical on every rank
    nb_tasks = len(tasks)
    nb_forwards_per_task = config["training"]["gradient_accumulation_steps"] # m
    nb_forwards_per_step = nb_tasks * nb_forwards_per_task # T x m
    dataloaders_tasks = build_dataloaders_train_per_task(dataset_training=dataset_training, processor=processor, config=config, rank=rank, world_size=world_size)
    starting_step = 0 # TODO: resuming, every stream then skips starting_step x m sub batches
    streams = [TaskStream(task=task, dataloader=dataloaders_tasks[task][0], sampler=dataloaders_tasks[task][1], skip_sub_batches=starting_step * nb_forwards_per_task) for task in tasks]
    # The train loader of build_dataloader_pre_tokenize is not used, only the val / eval_train ones
    _, dataloader_val, dataloader_eval_train, _ = build_dataloader_pre_tokenize(
        dataset_training=dataset_training,
        dataset_val=dataset_val,
        dataset_eval_train=dataset_eval_train,
        processor=processor,
        config=config,
        rank=rank,
        world_size=world_size
    )

    ### Optimizers of the step: union without duplicates of the optimizers / schedulers of the tasks of the mix ###
    optimizers = unique_in_order(optimizers_tasks, tasks)
    schedulers = unique_in_order(schedulers_tasks, tasks)
    # Task weights (config["training"]["task_weights"]), normalized to a mean of 1 over the mix: w'_t = w_t x T / sum(w)
    task_weights = TaskWeights(config_weights=config["training"].get("task_weights"), tasks=tasks)
    display_string_log_multi_gpu(f"Task weights (raw -> normalized): {task_weights}", rank=rank)
    # Gradient normalization per module: each sub batch loss is w'_t x loss / (T x m), then the gradients of each module
    # are multiplied by T / sum(w'_t of its tasks), so each module sees the weighted mean over its own tasks
    # (equal weights: T / n_module)
    nb_tasks_optimizers = nb_tasks_per_optimizer(optimizers_tasks, tasks, optimizers)
    gradient_factors = task_weights.gradient_factors(optimizers_tasks, optimizers)
    display_string_log_multi_gpu(f"Tasks (order of a step): {[task.value.name for task in tasks]}, {nb_forwards_per_task} forward(s) per task", rank=rank)
    display_string_log_multi_gpu(f"Nb tasks per optimizer: {nb_tasks_optimizers}, gradient factors: {gradient_factors}", rank=rank)

    ### Training ###
    display_string_log_multi_gpu(" The training will be in bf16 (fp32 master weights)" if bfloat16_training else " The training will be in fp32", rank=rank)
    display_string_log_multi_gpu(f"==== Training ====", rank=rank)
    if is_main_process:
        mlflow.set_experiment(config["training"]["experiment_name"])
        mlflow.start_run(run_name=config["training"]["run_name"])
        mlflow.log_dict(config, "config.json")
        mlflow.log_params(task_weights.to_dict())
    model.train()
    dist.barrier() # Wait for all processes to reach this point
    training_type = config["training"]["training_type"]
    steps = starting_step
    # Evaluation of the initial model (step 0, before any update): reference point for every metric
    if steps == 0:
        dict_metric_eval = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config, add_suffix="eval")
        dict_metric_train = eval_steps(model=model, dataloader_val=dataloader_eval_train, device=local_device, config=config, add_suffix="train")
        if is_main_process:
            mlflow.log_metrics({**dict_metric_eval, **dict_metric_train}, step=0)
        dist.barrier()
    while steps < config["training"]["nb_steps"]:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        sum_losses = {task: {} for task in tasks}
        # One step = t0, t1, ..., tT-1 repeated m times. Every rank goes through the same tasks in the same order, so
        # through the same FSDP units (e.g. the llm under no_grad for TEXT2PICTO/TEXT2SPEECH), otherwise the collectives hang.
        for _ in range(nb_forwards_per_task):
            for stream in streams:
                batch = stream.next()
                task = batch.pop("task")
                assert task == stream.task, f"Expected task {stream.task.value.name}, got {task.value.name}"
                batch = {k: v.to(device=local_device) for k, v in batch.items()}
                # No set_requires_gradient_sync(False) (see shard_model): each sub batch reduce-scatters its gradients
                # in fp32, they are accumulated in the fp32 sharded grads
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16_training):
                    output = model(**batch, training_type=training_type, task=task)
                    loss = output.compute_loss(task=task, training_type=training_type)
                (task_weights[task] * loss / nb_forwards_per_step).backward()
                for k, v in output.to_dict().items():
                    if k != "nb_tasks":
                        sum_losses[task][k] = sum_losses[task].get(k, 0.0) + v.detach().float()
                del output, loss, batch
        # Each module sees the mean over its own tasks, before the clipping
        scale_gradients(optimizers, gradient_factors)
        # One clipping per optimizer (= per trained module), not a global norm over the whole model
        grad_norms = clip_grad_norm_per_optimizer(optimizers, max_norm=float(config["training"]["gradient_clip"]))
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for scheduler in schedulers:
            scheduler.step()
        steps += 1
        if config["training"]["log_training_steps"]:
            # Average over the m sub batches of each task and over all the ranks (collective: every rank must call it)
            dict_log = {}
            for task in tasks:
                for k, v in sum_losses[task].items():
                    v = v / nb_forwards_per_task
                    dist.all_reduce(v, op=dist.ReduceOp.AVG)
                    dict_log["training_" + task.value.name + "_" + k] = v.item()
            # The norms are already reduced over the ranks (same value on every rank), index = position in optimizers
            for index, grad_norm in enumerate(grad_norms):
                dict_log["training_grad_norm_" + str(index)] = grad_norm.item()
            for index, optimizer in enumerate(optimizers):
                dict_log["training_lr_" + str(index)] = optimizer.param_groups[0]["lr"]
            if is_main_process:
                mlflow.log_metrics(dict_log, step=steps)
                print(dict_log)
        del sum_losses
        # Evaluate model: every rank runs the evaluation (FSDP needs all ranks for the all-gather), only rank 0 logs
        if steps % config["training"]["steps_evaluate_model"] == 0:
            dict_metric_eval = eval_steps(model=model, dataloader_val=dataloader_val, device=local_device, config=config, add_suffix="eval")
            dict_metric_train = eval_steps(model=model, dataloader_val=dataloader_eval_train, device=local_device, config=config, add_suffix="train")
            if is_main_process:
                mlflow.log_metrics({**dict_metric_eval, **dict_metric_train}, step=steps)
        if steps % config["training"]["steps_save_model"] == 0:
            save_model_fsdp(model=model, name_to_save=folder_to_save / (config["training"]["run_name"] + "_step_" + str(steps)), is_main_process=is_main_process)
        dist.barrier()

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
    trainer_fsdp_multitask(config=config)
