from collections import defaultdict
import os
from typing import get_args
import warnings
import numpy as np
from panta_gen.data_processing.collate import TextToSpeechCollateFT
import torch
import random
from timm.scheduler.cosine_lr import CosineLRScheduler
from panta_gen.data_processing import sampler
from panta_gen.data_processing.base_collate import GroupedPantaCollate, GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks, Modalities, TaskName, dict_task_name_available_task
from panta_gen.model.panta_encoder import PICTO_ID_TOKEN_INDEX
from panta_gen.data_processing.collate_tokenize_instruct import CollateTrainingTokenizeInstruct
from panta_gen.data_processing.dataset import PantaDataset, ParquetPantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.data_processing.utils import resolve_path
import logging
from torch.utils.data import DataLoader
from panta_gen.processor.base_processor import PantaProcessor
from torch import nn 

def display_gpu_info() -> None:
    """ Display basics information about the gpu"""
    gpu_available = torch.cuda.is_available()
    flash_attention_available = torch.backends.cuda.flash_sdp_enabled()
    bfloat16_available = torch.cuda.is_bf16_supported()
    display_string_log("GPU information")
    logging.info(f"GPU available: {gpu_available}")
    logging.info(f"Flash attention available: {flash_attention_available}")
    logging.info(f"Bfloat16 available: {bfloat16_available}")


def get_available_device() -> None:
    """ Get the available device"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def display_string_log(string: str) -> str:
    """ Useless function to make the general display more readable"""
    return logging.info(f"==== {string} ====")


def build_dataloader(
        dataset_training: UnifiedPantaDataset,
        dataset_val: UnifiedPantaDataset,
        processor: PantaProcessor,
        config: dict,
        rank: int,
        world_size: int,
        instruct: bool,
    ) -> tuple[DataLoader, DataLoader]:
    """
    Docstring for build_dataloader
    
    :param dataset_training: Description
    :type dataset_training: UnifiedPantaDataset
    :param dataset_val: Description
    :type dataset_val: UnifiedPantaDataset
    :param processor: Description
    :type processor: PantaProcessor
    :param config: Description
    :type config: dict
    :return: Description
    :rtype: tuple[DataLoader, DataLoader]
    """
    if not instruct:
        collate_fn = GroupedPantaCollate(processor)
    else:
        collate_fn = GroupedPantaCollateInstruct(processor)
    sampler_train = GlobalTaskDistributedSampler(
        datasets=dataset_training, # Dataset Training
        batch_size=config["training"]["batch_size"], 
        rank=rank,
        world_size=world_size,
        shuffle=True, # Shuffle should be true here
        apply_upsampling=config["training"]["apply_upsampling"] # if false, the sampling ratio is proportional to the dataset size
    )
    dataloader_train = torch.utils.data.DataLoader(
        dataset_training,
        sampler=sampler_train,
        batch_size=config["training"]["batch_size"],
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=4,
    )
    sampler_val = GlobalTaskDistributedSampler(
        datasets=dataset_val,
        batch_size=config["training"]["batch_size_val"],
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    dataloader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=config["training"]["batch_size_val"],
        collate_fn=collate_fn,
        num_workers=0
    )
    return dataloader_train, dataloader_val, sampler_train

def build_dataloader_pre_tokenize(
        dataset_training: UnifiedPantaDataset,
        dataset_val: UnifiedPantaDataset,
        dataset_eval_train: UnifiedPantaDataset,
        processor: PantaProcessor,
        config: dict,
        rank: int,
        world_size: int
    ) -> tuple[DataLoader, DataLoader]:
    """
    """
    # Pre-tokenized datasets are instruct; only the instruct collate handles picto_input_mode="id"
    collate_fn = CollateTrainingTokenizeInstruct(processor=processor, sampling_speaker_token=config["training"]["sampling_speaker_token"])
    sampler_train = GlobalTaskDistributedSampler(
        datasets=dataset_training, # Dataset Training
        batch_size=config["training"]["batch_size"], 
        rank=rank,
        world_size=world_size,
        shuffle=True, # Shuffle should be true here
        apply_upsampling=config["training"]["apply_upsampling"] # if false, the sampling ratio is proportional to the dataset size
    )
    dataloader_train = torch.utils.data.DataLoader(
        dataset_training,
        sampler=sampler_train,
        batch_size=config["training"]["batch_size"],
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=4,
    )
    sampler_val = GlobalTaskDistributedSampler(
        datasets=dataset_val,
        batch_size=config["training"]["batch_size_val"],
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    dataloader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=config["training"]["batch_size_val"],
        collate_fn=collate_fn,
        num_workers=4
    )
    sampler_eval_train = GlobalTaskDistributedSampler(
        datasets=dataset_eval_train,
        batch_size=config["training"]["batch_size_val"],
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    dataloader_eval_train = torch.utils.data.DataLoader(
        dataset_eval_train,
        sampler=sampler_eval_train,
        batch_size=config["training"]["batch_size_val"],
        collate_fn=collate_fn,
        num_workers=4
    )
    return dataloader_train, dataloader_val, dataloader_eval_train, sampler_train

def build_dataset(config_datasets: dict, current_path: str) -> tuple[UnifiedPantaDataset, UnifiedPantaDataset]:
    dataset_train_list = []
    dataset_dev_list = []
    for dataset in config_datasets["datasets"]:
        dataset_name = dataset
        dataset = config_datasets["datasets"][dataset_name]
        importance = dataset["importance"]
        if dataset["task"] not in get_args(TaskName):
            warnings.warn(
                f"The dataset '{dataset}' is not in TaskName",
                UserWarning
            )
        else:
            jsons_path = [
                resolve_path(path,  current_path) for path in dataset["paths"]
            ]
            task = dict_task_name_available_task[dataset["task"]]
            train_dataset = PantaDataset(
                name=dataset_name,
                jsons_path = jsons_path,
                task=task,
                importance=importance,
            )
            dev_dataset = train_dataset.split_dataset(nb_samples_val=config_datasets["nb_samples_val"])
            dataset_train_list.append(train_dataset)
            dataset_dev_list.append(dev_dataset)
    return  UnifiedPantaDataset(datasets=dataset_train_list), UnifiedPantaDataset(datasets=dataset_dev_list)


def build_datasets_pre_tokenize(config_datasets: dict, current_path: str) -> tuple[UnifiedPantaDataset, UnifiedPantaDataset]:
    dataset_train_list = []
    dataset_dev_list = []
    dataset_train_eval = []
    for dataset in config_datasets["datasets"]:
        dataset_name = dataset
        dataset = config_datasets["datasets"][dataset_name]
        importance = dataset["importance"]
        if dataset["task"] not in get_args(TaskName):
            warnings.warn(
                f"The dataset '{dataset}' is not in TaskName",
                UserWarning
            )
        else:
            parquet_path = [
                resolve_path(path,  current_path) for path in dataset["paths"]
            ]
            task = dict_task_name_available_task[dataset["task"]]
            train_dataset = ParquetPantaDataset(
                name=dataset_name,
                parquet_path = parquet_path,
                task=task,
                importance=importance,
            )
            dev_dataset = train_dataset.split_dataset(nb_samples_val=config_datasets["nb_samples_val"])
            dataset_train_list.append(train_dataset)
            dataset_dev_list.append(dev_dataset)
            dataset_train_eval.append(train_dataset.split_dataset_not_in_place(nb_samples_val=config_datasets["nb_samples_val"]))
    return  UnifiedPantaDataset(datasets=dataset_train_list), UnifiedPantaDataset(datasets=dataset_dev_list), UnifiedPantaDataset(datasets=dataset_train_eval)


def get_dtype(str_dtype: str):
    match str_dtype:
        case "float32":
            return torch.float32
        case "bfloat16":
            return torch.bfloat16
        case _:
            return torch.float32


def optimizer_constructor(str_optimizer: str):
    match str_optimizer:
        case "Adam":
            return torch.optim.Adam
        case "AdamW":
            return torch.optim.AdamW
        case "SGD":
            return torch.optim.SGD
        case _:
            raise ValueError(f"Optimizer {str_optimizer} is not supported")


def scheduler_constructor(str_scheduler: str):
    match str_scheduler:
        case "StepLR":
            return torch.optim.lr_scheduler.StepLR
        case "CosineAnnealingLR":
            return CosineSchedulerWithInternalState
        case _:
            raise ValueError(f"Scheduler {str_scheduler} is not supported")


class CosineSchedulerWithInternalState(CosineLRScheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.inter_step = 0
    
    def step(self) -> None:
        self.inter_step += 1
        super().step(epoch=self.inter_step)



def build_sub_batch(total_batch_size: int, sub_batch_size: int, batch, task: AvailableTasks, config, nb_tokens_per_picto: int) -> PantaDataset:

    if not (Modalities.PICTO_INPUT in task.value.inputs):
        return [
            {k: v[index_accumulation * sub_batch_size:(index_accumulation + 1) * sub_batch_size]
                                    for k, v in batch.items()}
            for index_accumulation in range(total_batch_size // sub_batch_size)
        ]
    else:
        index_accumulation_picto = 0
        index_accumulation_picto_id = 0
        sub_batch_output = []
        for sb_idx in range(total_batch_size // sub_batch_size):
            start = sb_idx * sub_batch_size
            end = (sb_idx + 1) * sub_batch_size
            if hasattr(config, "image_token_index"):
                id_img = config.image_token_index
            else:
                id_img = config.image_token_id

            # Nombre de pictos dans ce sous-batch
            nb_picto = (
                batch["input_ids"][start:end] == id_img
            ).sum().item() // nb_tokens_per_picto
            # Id mode: one placeholder token per picto
            nb_picto_id = (batch["input_ids"][start:end] == PICTO_ID_TOKEN_INDEX).sum().item()

            sub_batch = {}

            for k, v in batch.items():
                if k in ["pixel_values", "image_sizes"]:
                    sub_batch[k] = v[
                        index_accumulation_picto : index_accumulation_picto + nb_picto
                    ]
                elif k == "picto_ids_input":
                    sub_batch[k] = v[index_accumulation_picto_id : index_accumulation_picto_id + nb_picto_id]
                else:
                    sub_batch[k] = v[start:end]

            sub_batch_output.append(sub_batch)
            index_accumulation_picto += nb_picto
            index_accumulation_picto_id += nb_picto_id

        return sub_batch_output


def eval_steps(model: nn.Module, dataloader_val: DataLoader, device: torch.device, config: dict, add_suffix: str="val") -> dict:
    model.eval()
    with torch.no_grad():
        count_task = defaultdict(int)
        total_loss = defaultdict(float)
        for batch in dataloader_val:
            task = batch.pop("task")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**batch, training_type=config["training"]["training_type"], task=task)
                dict_output = output.to_dict()
                for k, v in dict_output.items():
                    if k != "nb_tasks":
                        total_loss[task.value.name + "_" + k] += v.detach().cpu().float().item()
                        count_task[task.value.name + "_" + k] += 1
            del output, dict_output, batch
        # Normalize loss
        for task in total_loss:
            total_loss[task] /= count_task[task]
        # With FSDP every rank runs the evaluation: only rank 0 logs
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            logging.info(f"==== Validation loss: {total_loss} ====")
    model.train()
    final_dict = { add_suffix + "_" + k: v  for k, v in total_loss.items() }
    return final_dict



def set_seed(seed: int=42) -> None:
    """Sets the seed of the experiment for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)                  # NumPy
    torch.manual_seed(seed)               # CPU
    torch.cuda.manual_seed(seed)          # GPU
    torch.cuda.manual_seed_all(seed)      # Multi-GPU
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Instruct tasks: text, picto and speech outputs in the same forward
INSTRUCT_TASKS = (AvailableTasks.PICTO2TEXTPICTOSPEECH, AvailableTasks.TEXT2TEXTPICTOSPEECH)


def clip_grad_norm_per_module(model: nn.Module, task: AvailableTasks, max_norm: float) -> dict[str, torch.Tensor]:
    """ Clip the gradient norm, independently per module for the instruct tasks.

    For an instruct task, the text model (llm + lm_head), the audio decoder and the picto decoder are clipped
    separately: the norm of one module (e.g. the large norm of the audio decoder) does not shrink the update of the
    others. For the other tasks, the gradient norm is clipped globally over the whole model.

    Collective with FSDP (DTensor gradients): every rank must call it, with the same task.

    Returns:
        dict[str, torch.Tensor]: norm of the gradients before clipping, per module ("total" for the non-instruct tasks)
    """
    if task in INSTRUCT_TASKS:
        groups = {
            "text": model.text_model.parameters(),
            "audio": model.decoder_audio.parameters(),
            "picto": model.decoder_picto.parameters(),
        }
    else:
        groups = {"total": model.parameters()}
    # The parameters without gradient (frozen, or not used by the task) are ignored by clip_grad_norm_
    return {name: torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm) for name, params in groups.items()}


class EmaLossNormalizer:
    """ Dynamic normalization of the losses of the instruct tasks by an exponential moving average (EMA) of each loss.

    w_k = K * (1 / ema_k) / sum_i (1 / ema_i), with K the number of losses of the task: the weights sum to K, so the
    scale of the step stays the one of the plain mean (the llm optimizer is shared with the non-instruct tasks).
    Since the EMA is not in the graph, the gradient of w_k * L_k is ~ grad(log L_k): each modality counts by its
    relative progress, whatever the scale of its loss (e.g. audio ~5 vs text ~0.6).

    The EMA is kept per task and updated once per step of the task. The losses given to update must be averaged over
    the ranks, so that the weights are the same on every rank.
    """
    def __init__(self, beta: float = 0.9) -> None:
        self.beta = beta
        self.ema: dict[AvailableTasks, dict[str, float]] = defaultdict(dict)

    def weights(self, task: AvailableTasks) -> dict[str, float] | None:
        """ Weights of the losses of the task, None (= plain mean) for a non-instruct task or before its first step"""
        if task not in INSTRUCT_TASKS or not self.ema[task]:
            return None
        inverse = {k: 1.0 / v for k, v in self.ema[task].items()}
        total = sum(inverse.values())
        return {k: len(inverse) * v / total for k, v in inverse.items()}

    def update(self, task: AvailableTasks, losses: dict[str, float]) -> None:
        """ Update the EMA of the losses of an instruct task with the losses of the current step"""
        if task not in INSTRUCT_TASKS:
            return
        ema = self.ema[task]
        for k, v in losses.items():
            # First step of the task: the EMA starts at the current loss
            ema[k] = v if k not in ema else self.beta * ema[k] + (1 - self.beta) * v


def display_learning_rate(dict_optimizers: dict[str, list[torch.optim.Optimizer]]) -> dict:
    """Displays the learning rate of the optimizers."""
    output_dict = {}
    for task in dict_optimizers:
        for index, optimizer in enumerate(dict_optimizers[task]):
            output_dict[task.value.name + "_"+ "lr"+ "_" + str(index)] = optimizer.param_groups[0]["lr"]
    return output_dict




def build_dataloader_ft_speech(
        dataset_training: UnifiedPantaDataset,
        dataset_val: UnifiedPantaDataset,
        processor: PantaProcessor,
        config: dict,
        rank: int,
        world_size: int,
        audio_token: torch.Tensor
    ) -> tuple[DataLoader, DataLoader]:
    """
    Docstring for build_dataloader
    
    :param dataset_training: Description
    :type dataset_training: UnifiedPantaDataset
    :param dataset_val: Description
    :type dataset_val: UnifiedPantaDataset
    :param processor: Description
    :type processor: PantaProcessor
    :param config: Description
    :type config: dict
    :return: Description
    :return: torch.tensor
    :rtype: tuple[DataLoader, DataLoader]
    """
    collate_fn = TextToSpeechCollateFT(processor=processor, audio_token=audio_token)
    sampler_train = GlobalTaskDistributedSampler(
        datasets=dataset_training, # Dataset Training
        batch_size=config["training"]["batch_size"], 
        rank=rank,
        world_size=world_size,
        shuffle=True, # Shuffle should be true here
        apply_upsampling=config["training"]["apply_upsampling"] # if false, the sampling ratio is proportional to the dataset size
    )
    dataloader_train = torch.utils.data.DataLoader(
        dataset_training,
        sampler=sampler_train,
        batch_size=config["training"]["batch_size"],
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=0,
    )
    sampler_val = GlobalTaskDistributedSampler(
        datasets=dataset_val,
        batch_size=config["training"]["batch_size_val"],
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    dataloader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=config["training"]["batch_size_val"],
        collate_fn=collate_fn,
        num_workers=0
    )
    return dataloader_train, dataloader_val, sampler_train