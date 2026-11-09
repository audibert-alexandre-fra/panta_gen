"""Utils for the multitask training (training_fully_sharded_multitask_pre_tokenize.py): every step contains all the tasks of the mix."""
import logging

import torch

from torch.utils.data import DataLoader

from panta_gen.data_processing.base_dataset import AvailableTasks, dict_task_name_available_task
from panta_gen.data_processing.collate_tokenize import CollateTrainingTokenize
from panta_gen.data_processing.dataset import UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.base_processor import PantaProcessor


def ordered_tasks(dataset_training: UnifiedPantaDataset) -> list[AvailableTasks]:
    """ Tasks of the training mix in a fixed order, identical on every rank.

    UnifiedPantaDataset.tasks() goes through a set: its order depends on the hash of the enum names, which is randomized
    per process (PYTHONHASHSEED), so it can differ between ranks. The order of the AvailableTasks definition is used instead.
    """
    tasks = set(dataset_training.tasks())
    return [task for task in AvailableTasks if task in tasks]


def build_dataloaders_train_per_task(
        dataset_training: UnifiedPantaDataset,
        processor: PantaProcessor,
        config: dict,
        rank: int,
        world_size: int,
        num_workers: int = 2,
    ) -> dict[AvailableTasks, tuple[DataLoader, GlobalTaskDistributedSampler]]:
    """ Build one training DataLoader per task, the datasets of a same task are merged in the same loader.

    Batch sizes (see TODO_multitask_batch.md):
        B = config["training"]["batch_size"] (per GPU and per step), m = config["training"]["gradient_accumulation_steps"]
        (forwards per task), T = number of tasks, size of a forward s = B / (T x m).

    Each loader only sees one task, so every batch is mono-task and carries the same task on every rank.

    Returns:
        dict[AvailableTasks, tuple[DataLoader, GlobalTaskDistributedSampler]]: ordered as ordered_tasks(dataset_training)
    """
    tasks = ordered_tasks(dataset_training)
    nb_tasks = len(tasks)
    batch_size = config["training"]["batch_size"]
    nb_forwards_per_task = config["training"]["gradient_accumulation_steps"]
    assert batch_size % (nb_tasks * nb_forwards_per_task) == 0, (
        f"batch_size ({batch_size}) must be a multiple of nb_tasks x gradient_accumulation_steps ({nb_tasks} x {nb_forwards_per_task})"
    )
    sub_batch_size = batch_size // (nb_tasks * nb_forwards_per_task)
    collate_fn = CollateTrainingTokenize(processor=processor, sampling_speaker_token=config["training"]["sampling_speaker_token"])
    dataloaders = {}
    for task in tasks:
        dataset_task = UnifiedPantaDataset(datasets=[ds for ds in dataset_training.datasets if ds.tasks == task])
        # Guard: at least one full sub batch on every rank
        assert len(dataset_task) >= sub_batch_size * world_size, (
            f"Task {task.value.name}: {len(dataset_task)} samples, less than sub_batch_size x world_size ({sub_batch_size} x {world_size})"
        )
        sampler_task = GlobalTaskDistributedSampler(
            datasets=dataset_task,
            batch_size=sub_batch_size,
            rank=rank,
            world_size=world_size,
            seed=config["training"]["seed"],
            shuffle=True,
            apply_upsampling=config["training"]["apply_upsampling"] # between the datasets of this task only
        )
        dataloader_task = DataLoader(
            dataset_task,
            sampler=sampler_task,
            batch_size=sub_batch_size,
            collate_fn=collate_fn,
            num_workers=num_workers,
            drop_last=True,
        )
        dataloaders[task] = (dataloader_task, sampler_task)
        logging.info(f"Task {task.value.name}: {len(dataset_task)} samples, {dataset_task.nb_datasets()} dataset(s), sub batch size {sub_batch_size}")
    return dataloaders


class TaskStream:
    """ Endless stream of mono-task sub batches for one task: when the DataLoader of the task is exhausted, the epoch of
    this task is incremented (new permutation, see GlobalTaskDistributedSampler.set_epoch) and a new iterator is created.
    Each task has its own epoch counter, the datasets of the different tasks do not have the same size.

    Resuming: skip_sub_batches = number of sub batches of this task already consumed (k x m at step k), the epoch and the
    position inside the epoch are recomputed from it (no saved state).
    """
    def __init__(self, task: AvailableTasks, dataloader: DataLoader, sampler: GlobalTaskDistributedSampler, skip_sub_batches: int = 0) -> None:
        self.task = task
        self.dataloader = dataloader
        self.sampler = sampler
        # len(sampler) = number of indices over all the ranks of one epoch, one sub batch = batch_size x world_size of them
        self.nb_sub_batches_per_epoch = len(sampler) // sampler.effective_batch_size
        assert self.nb_sub_batches_per_epoch > 0, f"Task {task.value.name}: no full sub batch in one epoch"
        self.epoch = skip_sub_batches // self.nb_sub_batches_per_epoch
        self.sampler.set_epoch(self.epoch, starting_steps=skip_sub_batches % self.nb_sub_batches_per_epoch or None)
        self.iterator = iter(self.dataloader)

    def next(self) -> dict:
        try:
            return next(self.iterator)
        except StopIteration:
            self.epoch += 1
            logging.info(f"Task {self.task.value.name}: new epoch {self.epoch}")
            self.sampler.set_epoch(self.epoch, starting_steps=None)
            self.iterator = iter(self.dataloader)
            return next(self.iterator)


def unique_in_order(items_per_task: dict[AvailableTasks, list], tasks: list[AvailableTasks]) -> list:
    """ Union of the optimizers (or schedulers) of the tasks, without duplicates (the llm optimizer is shared by every
    task with a text output), in a deterministic order identical on every rank (the clipping is a collective). """
    seen = set()
    output = []
    for task in tasks:
        for item in items_per_task[task]:
            if id(item) not in seen:
                seen.add(id(item))
                output.append(item)
    return output


def nb_tasks_per_optimizer(optimizers_tasks: dict[AvailableTasks, list], tasks: list[AvailableTasks], optimizers: list) -> list[int]:
    """ For each optimizer (= trained module), the number of tasks of the mix that update it: llm = tasks with a text
    output (TEXT2PICTO / TEXT2SPEECH run the llm under no_grad), decoder audio = tasks with a speech output, decoder picto
    = tasks with a picto output. """
    return [sum(1 for task in tasks if any(opt is optimizer for opt in optimizers_tasks[task])) for optimizer in optimizers]


@torch.no_grad()
def scale_gradients(optimizers: list, factors: list[float]) -> None:
    """ Multiply in place the gradients of each optimizer by its factor (works on the DTensor gradients of FSDP2). """
    for optimizer, factor in zip(optimizers, factors):
        if factor == 1.0:
            continue
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    param.grad.mul_(factor)


class TaskWeights:
    """ Weights of the tasks of the training mix (config["training"]["task_weights"]: task name -> weight).

    - the tasks of the YAML which are not in the training mix are removed (warning);
    - the tasks of the mix which are not in the YAML get the weight 1.0 (warning), no YAML block = equal weights;
    - normalization: w'_t = w_t x T / sum(w), so the mean of the weights over the mix is 1. With equal weights every
      w'_t = 1, i.e. exactly the unweighted training (loss / (T x m)).

    The weighted loss of a sub batch is w'_t x loss / (T x m). For a module (optimizer), its gradients are multiplied by
    T / sum(w'_t over the tasks of the module) (see gradient_factors): each module sees the weighted mean over its own
    tasks, so the weights only change the balance between the tasks which share a module (e.g. the llm).
    """
    def __init__(self, config_weights: dict[str, float] | None, tasks: list[AvailableTasks]) -> None:
        config_weights = dict(config_weights or {})
        unknown = [name for name in config_weights if name not in dict_task_name_available_task]
        assert len(unknown) == 0, f"Unknown task(s) in task_weights: {unknown}, available: {list(dict_task_name_available_task)}"
        not_in_mix = [name for name in config_weights if dict_task_name_available_task[name] not in tasks]
        if not_in_mix:
            logging.warning(f"task_weights: {not_in_mix} not in the training mix, removed")
        missing = [task.value.name for task in tasks if task.value.name not in config_weights]
        if missing and config_weights:
            logging.warning(f"task_weights: no weight for {missing}, weight 1.0 used")
        self.tasks = tasks
        self.raw_weights: dict[AvailableTasks, float] = {task: float(config_weights.get(task.value.name, 1.0)) for task in tasks}
        for task, weight in self.raw_weights.items():
            assert weight > 0, f"task_weights: the weight of {task.value.name} must be > 0, got {weight}"
        total = sum(self.raw_weights.values())
        self.weights: dict[AvailableTasks, float] = {task: weight * len(tasks) / total for task, weight in self.raw_weights.items()}

    def __getitem__(self, task: AvailableTasks) -> float:
        """ Normalized weight w'_t of the task (mean 1 over the mix). """
        return self.weights[task]

    def gradient_factors(self, optimizers_tasks: dict[AvailableTasks, list], optimizers: list) -> list[float]:
        """ For each optimizer: T / sum(w'_t over the tasks of the mix which update it). Equal weights -> T / n_module. """
        factors = []
        for optimizer in optimizers:
            weight_sum = sum(self.weights[task] for task in self.tasks if any(opt is optimizer for opt in optimizers_tasks[task]))
            assert weight_sum > 0, "An optimizer of the union is updated by no task"
            factors.append(len(self.tasks) / weight_sum)
        return factors

    def to_dict(self) -> dict[str, float]:
        """ Normalized weights by task name (mlflow logs). """
        return {"task_weight_" + task.value.name: weight for task, weight in self.weights.items()}

    def __repr__(self) -> str:
        return ", ".join(f"{task.value.name}: {self.raw_weights[task]} -> {self.weights[task]:.3f}" for task in self.tasks)
