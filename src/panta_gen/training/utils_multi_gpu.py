import os

import torch.distributed as dist
import idr_torch 
import torch
import logging

from panta_gen.data_processing.base_dataset import dict_task_name_available_task, dict_available_task_task_name


def setup_distributed() -> torch.device:
    """
    Setup the distributed training environment. On Jean Zay
    """
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=idr_torch.size,
        rank=idr_torch.rank,
    )
    local_rank = idr_torch.local_rank
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def display_string_log_multi_gpu(string: str, rank: int) -> str:
    """ Useless function to make the general display more readable"""
    if rank == 0: 
        return logging.info(f"==== {string} ====")

def save_optimizers_and_steps(
        optimizers: dict[str, list[torch.optim.Optimizer]],
        schedulers: dict,
        steps: int,
        epochs_training_steps: int,
        epochs: int,
        checkpoint_path: str
    ) -> None:
    torch.save({
        'optimizer_state_dict': {task.value.name: [opt.state_dict() for opt in optimizers[task]] for task in optimizers},
        'scheduler_state_dict': {task.value.name: [scheduler.state_dict() for scheduler in schedulers[task]] for task in schedulers},
        'step': steps,
        'epochs_training_steps': epochs_training_steps,
        'epoch': epochs
    }, str(checkpoint_path))


def load_optimizers_and_steps(checkpoint_path: str, optimizers: dict[str, list[torch.optim.Optimizer]], schedulers: dict) -> tuple[dict[str, list[torch.optim.Optimizer]], int, int]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    optimizers_checkpoint = checkpoint['optimizer_state_dict']
    optimizer_groups = {}
    for task, optimizer_list in optimizers.items():
        for idx, opt in enumerate(optimizer_list):
            optimizer_groups.setdefault(id(opt), []).append((task, idx))

    for group in optimizer_groups.values():
        task, idx = group[0]
        # load_state_dict restores the hyperparameters of the checkpoint: keep the betas of the current config
        config_betas = [param_group.get("betas") for param_group in optimizers[task][idx].param_groups]
        # Charger son state_dict
        optimizers[task][idx].load_state_dict(
            optimizers_checkpoint[dict_available_task_task_name[task]][idx]
        )
        for param_group, betas in zip(optimizers[task][idx].param_groups, config_betas):
            if betas is not None:
                param_group["betas"] = betas
        reference_optimizer = optimizers[task][idx]
        for other_task, other_idx in group[1:]:
            optimizers[other_task][other_idx] = reference_optimizer

    scheduler_groups = {}
    scheduler_checkpoints = checkpoint['scheduler_state_dict']

    for task, scheduler_list in schedulers.items():
        for idx, sch in enumerate(scheduler_list):
            scheduler_groups.setdefault(id(sch), []).append((task, idx))

    for group in scheduler_groups.values():
        task, idx = group[0]
        # Charger son state_dict
        schedulers[task][idx].load_state_dict(
            scheduler_checkpoints[dict_available_task_task_name[task]][idx]
        )
        reference_scheduler = schedulers[task][idx]
        for other_task, other_idx in group[1:]:
            schedulers[other_task][other_idx] = reference_scheduler
    steps = checkpoint['step']
    epochs = checkpoint['epoch']
    epochs_training_steps = checkpoint['epochs_training_steps']
    return optimizers, schedulers, steps, epochs_training_steps, epochs


def setup_ddp(type_ddp: str) -> None:
    match type_ddp:
        case "jeanzay":
            local_device = setup_distributed()
            rank = idr_torch.rank  # ou torch.distributed.get_rank()
            world_size = idr_torch.size
            local_rank = idr_torch.local_rank
        case "single_node":
            dist.init_process_group(backend="nccl")
            local_rank = int(os.environ["LOCAL_RANK"])  # Local GPU ID on the current machine
            world_size = int(os.environ["WORLD_SIZE"])  # Total number of GPUs (processes)
            local_device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(local_rank)
            rank = local_rank
        case _:
            raise ValueError("type_ddp should be either 'jeanzay' or 'single_node'")
    is_main_process = rank == 0
    return local_device, rank, world_size, local_rank, is_main_process