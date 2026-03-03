"""
Global task distributed sampler for training on multiple tasks. Inspired from https://github.com/pytorch/pytorch/blob/main/torch/utils/data/distributed.py
"""
import math
from torch.utils.data.sampler import Sampler
import torch
from panta_gen.data_processing.dataset import UnifiedPantaDataset
import logging

class GlobalTaskDistributedSampler(Sampler):

    def __init__(
        self,
        datasets: UnifiedPantaDataset,
        batch_size: int,
        rank: int,
        world_size: int,
        seed: int = 0,
        shuffle: bool = True,
        apply_upsampling: bool = False
    ):
        
        """
        Initialize the GlobalTaskDistributedSampler.

        Args:
            datasets: UnifiedPantaDataset to sample from.
            batch_size: The batch size to sample.
            rank: The rank of the current process.
            world_size: The total number of processes.
            seed: The seed for the random number generator.
            shuffle: Whether to shuffle the samples or not.
            apply_upsampling: Whether to apply upsampling or not
        """
        self.length: int | None = None # Compute on the fly
        self.datasets: UnifiedPantaDataset = datasets
        self.batch_size: int = batch_size
        self.rank: int = rank
        self.world_size: int = world_size
        self.seed: int = seed
        self.shuffle: int = shuffle
        self.epoch: int = 0 # used for deterministic shuffling; should be set to the current epoch
        self.effective_batch_size: int = self.batch_size * self.world_size
        if apply_upsampling:
            self.upsampling_factor = datasets.compute_dataset_upsampling() # Compute the upsampling factor
        else:
            self.upsampling_factor = [1 for _ in range(len(datasets.datasets))] # No upsampling
        logging.info("Upsampling factor: {}".format(self.upsampling_factor))
        self.starting_steps = None

    def set_epoch(self, epoch: int, starting_steps: int | None = None) -> None:
        """
        Set the epoch for the sampler.

        Args:
            epoch (int): The epoch number.
            starting_steps (int, optional): The number of steps to start from.
        """
        self.epoch = epoch
        self.starting_steps = starting_steps
    
    def __len__(self) -> int:
        """
        Return the length of the sampler.

        The length is calculated as the total number of batches that can be sampled
        from the dataset, divided by the effective batch size (which is the product of
        the batch size and the world size).

        The length is calculated only once, and then cached for future calls.
        """
        indices = []
        for index, (factor_upsampling, dataset) in enumerate(zip(self.upsampling_factor, self.datasets.datasets)):
            integer_upsampling = math.ceil(factor_upsampling)
            indice_dataset = []
            for _ in range(integer_upsampling):
                indice_dataset.append(torch.arange(len(dataset)))
            indice_dataset = torch.cat(indice_dataset)
            indice_dataset = indice_dataset[:int(len(dataset) * factor_upsampling) // self.effective_batch_size * self.effective_batch_size].tolist()
            indices.extend([(index, idx) for idx in indice_dataset])
        self.length = len(indices)
        return self.length
        
    def __iter__(self):
        """
        Yield batches of indices from the dataset.

        If shuffle is True, the dataset is deterministically shuffled at each epoch.
        The shuffling is done by generating a random permutation of the dataset indices
        using a torch generator with a manual seed set to the sum of the seed and the epoch.
        The permutation is then divided into batches of size effective_batch_size, and the batches
        are yielded in order.

        If shuffle is False, the dataset is yielded in order without shuffling.

        The yielded batches are divided into chunks of size effective_batch_size, and the chunks
        are yielded in order.

        The length of the sampler is calculated as the total number of batches that can be
        sampled from the dataset, divided by the effective batch size (which is the product of
        the batch size and the world size).

        The length is calculated only once, and then cached for future calls.
        """
        if self.shuffle:
            # Deterministic shuffling
            g = torch.Generator()
            indices = []
            g.manual_seed(self.seed + self.epoch)
            for index, (factor_upsampling, dataset) in enumerate(zip(self.upsampling_factor, self.datasets.datasets)):
                integer_upsampling = math.ceil(factor_upsampling)
                indice_dataset = []
                for _ in range(integer_upsampling):
                    indice_dataset.append(torch.randperm(len(dataset), generator=g))
                indice_dataset = torch.cat(indice_dataset)
                indice_dataset = indice_dataset[:int(len(dataset) * factor_upsampling) // self.effective_batch_size * self.effective_batch_size].tolist()
                indices.extend([(index, idx) for idx in indice_dataset])
            indices_permute = torch.randperm(len(indices) // self.effective_batch_size, generator=g) # Index each batch
            indices = [indices[idx * self.effective_batch_size: (idx + 1) * self.effective_batch_size] for idx in indices_permute] # Permute each batch
            indices = [idx for batch in indices for idx in batch] # Flatten
        else:
            # No shulffing
            indices = []
            for index, (factor_upsampling, dataset) in enumerate(zip(self.upsampling_factor, self.datasets.datasets)):
                integer_upsampling = math.ceil(factor_upsampling)
                indice_dataset = []
                for _ in range(integer_upsampling):
                    indice_dataset.append(torch.arange(len(dataset)))
                indice_dataset = torch.cat(indice_dataset)
                indice_dataset = indice_dataset[:int(len(dataset) * factor_upsampling) // self.effective_batch_size * self.effective_batch_size].tolist()
                indices.extend([(index, idx) for idx in indice_dataset])
        # Sanity Check
        assert len(indices) % self.effective_batch_size == 0, (
            f"Indices size {len(indices)} is not a multiple of effective_batch_size {self.effective_batch_size}\n"
            f"Please check your batch size and world size configuration."
        )
        if self.starting_steps is not None:
            indices = indices[self.starting_steps*self.effective_batch_size:]
            self.starting_steps = None
        rank_indices = indices[self.rank: len(indices): self.world_size]
        return iter(rank_indices)
