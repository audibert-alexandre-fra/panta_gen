"""
Global task distributed sampler for training on multiple tasks. Inspired from https://github.com/pytorch/pytorch/blob/main/torch/utils/data/distributed.py
"""
from torch.utils.data.sampler import Sampler
import torch
from panta_gen.data_processing.dataset import UnifiedPantaDataset

class GlobalTaskDistributedSampler(Sampler):

    def __init__(
        self,
        datasets: UnifiedPantaDataset,
        batch_size: int,
        rank: int,
        world_size: int,
        seed: int = 0,
        shuffle: bool = True
    ):
        """
        Initialize the GlobalTaskDistributedSampler.

        Args:
            datasets (UnifiedPantaDataset): The dataset to sample from.
            batch_size (int): The batch size for each rank.
            rank (int): The rank of the current process.
            world_size (int): The total number of processes.
            seed (int, optional): The manual seed to use for shuffling. Defaults to 0.
            shuffle (bool, optional): Whether to shuffle the dataset at each epoch. Defaults to True.
        """
        self.length: int = None
        self.datasets = datasets
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.effective_batch_size = self.batch_size * self.world_size

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch for the sampler.

        Args:
            epoch (int): The epoch number.
        """
        self.epoch = epoch
    
    def __len__(self):
        """
        Return the length of the sampler.

        The length is calculated as the total number of batches that can be sampled
        from the dataset, divided by the effective batch size (which is the product of
        the batch size and the world size).

        The length is calculated only once, and then cached for future calls.
        """
        if self.length is None:
            indices = []
            for index, dataset in enumerate(self.datasets.datasets):
                indice_dataset = indice_dataset[: len(dataset) // self.effective_batch_size * self.effective_batch_size]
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
            for index, dataset in enumerate(self.datasets.datasets):
                indice_dataset = torch.randperm(len(dataset), generator=g)
                indice_dataset = indice_dataset[: len(dataset) // self.effective_batch_size * self.effective_batch_size].tolist()
                indices.extend([(index, idx) for idx in indice_dataset])
            indices_permute = torch.randperm(len(indices) // self.effective_batch_size, generator=g)
            indices = [indices[idx * self.effective_batch_size: (idx + 1) * self.effective_batch_size] for idx in indices_permute]
            indices = [idx for batch in indices for idx in batch] 
        else:
            indices = []
            for index, dataset in enumerate(self.datasets.datasets):
                indice_dataset = list(range(len(dataset)))
                indice_dataset = indice_dataset[: len(dataset) // self.effective_batch_size * self.effective_batch_size]
                indices.extend([(index, idx) for idx in indice_dataset])

        assert len(indices) % self.effective_batch_size == 0, (
            f"Indices size {len(indices)} is not a multiple of effective_batch_size {self.effective_batch_size}\n"
            f"Please check your batch size and world size configuration."
        )
        rank_indices = indices[self.rank: len(indices): self.world_size]
        return iter(rank_indices)
