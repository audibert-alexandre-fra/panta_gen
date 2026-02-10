from typing import get_args
import warnings
import torch

from panta_gen.data_processing.base_dataset import AvailableTasks, Modalities, TaskName, dict_task_name_available_task
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.utils import resolve_path

def get_available_device() -> None:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataset(config_datasets: dict, current_path: str) -> tuple[UnifiedPantaDataset, UnifiedPantaDataset]:
    dataset_train_list = []
    dataset_dev_list = []
    print(config_datasets)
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
            dev_dataset = train_dataset.split_dataset(ratio_split=config_datasets["ratio_split"])
            dataset_train_list.append(train_dataset)
            dataset_dev_list.append(dev_dataset)
    return  UnifiedPantaDataset(datasets=dataset_train_list), UnifiedPantaDataset(datasets=dataset_dev_list)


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
            return torch.optim.lr_scheduler.CosineAnnealingLR
        case _:
            raise ValueError(f"Scheduler {str_scheduler} is not supported")


def build_sub_batch(total_batch_size: int, sub_batch_size: int, batch, task: AvailableTasks, config) -> PantaDataset:
    if not (Modalities.PICTO in task.value.inputs):
        return [
            {k: v[index_accumulation * sub_batch_size:(index_accumulation + 1) * sub_batch_size]
                                    for k, v in batch.items()}
            for index_accumulation in range(total_batch_size // sub_batch_size)
        ]
    else:
        index_accumulation_picto = 0
        sub_batch_output = []
        for sb_idx in range(total_batch_size // sub_batch_size):
            start = sb_idx * sub_batch_size
            end = (sb_idx + 1) * sub_batch_size

            # Nombre de pictos dans ce sous-batch
            nb_picto = (
                batch["input_ids"][start:end] == config.image_token_id
            ).sum().item()

            sub_batch = {}

            for k, v in batch.items():
                if k in ["pixel_values", "image_sizes"]:
                    sub_batch[k] = v[
                        index_accumulation_picto : index_accumulation_picto + nb_picto
                    ]
                else:
                    sub_batch[k] = v[start:end]

            sub_batch_output.append(sub_batch)
            index_accumulation_picto += nb_picto

        return sub_batch_output