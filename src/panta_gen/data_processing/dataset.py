""" Our dataset module to deal with all modalities"""
from pathlib import Path
from typing import Any

import numpy as np
import torch

from panta_gen.data_processing.base_dataset import AvailableTasks, BasePantaDataset, Modalities, ModalityInfo
from panta_gen.data_processing.utils import read_json, resolve_path
from panta_gen.data_processing.utils import resolve_path
from typing_extensions import override
import random
import pyarrow.parquet as pq
from copy import deepcopy

class PantaDataset(BasePantaDataset):
    """Dataset for handling text and speech data pairs."""
    
    def __init__(
        self,
        jsons_path: list[str],
        task: AvailableTasks,
        process_data: bool=True,
        name: str | None=None,
        importance: int=1,
        *args,
        **kwargs
    ) -> None:
        """ Single Task dataset

        Args:
            jsons_path (list[str]): List of json paths (it is better to use absolute path)
            task (AvailableTasks): One task in AvailableTasks
            process_data (bool, optional): If we want to process jsons_path. Defaults to True.
            name (str | None, optional): The name of the dataset. Defaults to None.
            importance (int, optional): The importance of the dataset for sampling. Defaults to 1.
        """
        super().__init__(*args, **kwargs)
        if process_data:
            self.dataset: list[dict] = self.init_dataset(jsons_path=jsons_path)
        else:
            self.dataset: list[dict] = jsons_path
        assert isinstance(task, AvailableTasks), "task should be of type AvailableTasks"
        self._task: AvailableTasks = task
        self.name = name if name is not None else task.value.name + "_" + str(importance)
        self.importance = importance
        assert importance > 0, "Important of the datasets should be strictly positive."
    
    def init_dataset(self, jsons_path: list[str]) -> list[dict[str, Any]]:
        """
        Initialize the dataset from a list of JSON files.
        
        Args:
            jsons_path: List of paths to the JSON files containing the dataset.
        
        Returns:
            List of dictionaries containing the dataset information.
        """
        datasets = []
        for dataset_path in jsons_path:
            new_dataset = read_json(dataset_path)
            # new_dataset_path_absolute_path = Path(dataset_path).resolve().parent
            # for i, data in enumerate(new_dataset):
            #     for single_key in data.keys():
            #         if "path" in single_key and isinstance(data[single_key], (str, Path)):
            #             new_dataset[i][single_key] = resolve_path(data[single_key], new_dataset_path_absolute_path)
            datasets.extend(new_dataset)
        return datasets

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, str]:
        """Retrieve a sample from the dataset.
        
        Args:
            index: Index of the sample.
            
        Returns:
            Dictionary containing text and speech_paths or pictos_paths
        """
        sample = {}
        for modality in self._task.value.inputs:
            sample[modality.value.name] = modality.value.process(self.dataset[index][modality.value.name])
        for modality in self._task.value.outputs:
            sample[modality.value.name] = modality.value.process(self.dataset[index][modality.value.name])
        return sample

    @property
    @override
    def tasks(self) -> AvailableTasks:
        """Return the task of the dataset."""
        return self._task
    
    def split_dataset(self, nb_samples_val: int=100, shuffle: bool=False) -> "PantaDataset":
        """ Method to split the dataset into two parts, nb_samples_val defines the size of the scode part

        Args:
            nb_samples_val (int, optional): The size of the seconde part. Defaults to 100.
            shuffle: bool, optional: If we want to shuffle the dataset, be carefull on the impact for multi_gpu. Defaults to False.
        Returns:
            PantaDataset: Return the exactacted dataset. Warning the subsampling is done in place for the original pantadataset
        """
        if shuffle:
            random.shuffle(self.dataset)
        # Split the dataset
        self.dataset, extracted_dataset = self.dataset[:-nb_samples_val], self.dataset[-nb_samples_val:]
        new_dataset = PantaDataset(jsons_path=extracted_dataset, task=self.tasks, process_data=False) # No need to process the data for the new dataset
        return new_dataset


import pyarrow.parquet as pq
import torch
from pathlib import Path
from typing import Any
from copy import deepcopy
import random


class ParquetPantaDataset(BasePantaDataset):
    """
    PantaDataset which treat parquet files.
    Uses lazy loading to avoid OOM: only a lightweight index is kept in RAM,
    actual data is read from disk on demand in __getitem__.
    """

    def __init__(self,
                 parquet_path: list[str],
                 task: AvailableTasks,
                 name: str | None = None,
                 importance: int = 1,
                 process_data: bool = True,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(task, AvailableTasks), "task should be of type AvailableTasks"
        self._task: AvailableTasks = task
        self.importance = importance
        assert importance > 0, "Important of the datasets should be strictly positive."
        self.name = name if name is not None else task.value.name + "_" + str(importance)

        if process_data:
            # Build a lightweight index instead of loading everything into RAM
            self._index: list[tuple[str, int, int]] = self._build_index(parquet_path)
        else:
            # Used by split_dataset: parquet_path already contains a pre-built index
            self._index: list[tuple[str, int, int]] = parquet_path

    def __len__(self) -> int:
        return len(self._index)

    def _build_index(self, parquet_path: list[str]) -> list[tuple[str, int, int]]:
        """
        Build a lightweight index from a list of Parquet files.
        Only file metadata is read — no actual data is loaded into RAM.

        Args:
            parquet_path: List of paths to the Parquet files containing the dataset.

        Returns:
            List of tuples (file_path, row_group_idx, row_idx) for each sample.
        """
        index = []
        for dataset_path in parquet_path:
            path = Path(dataset_path)
            if not path.exists():
                raise ValueError(f"Path {dataset_path} doesn't exist")

            table = pq.ParquetFile(path)
            self.sanity_check(table)

            for i in range(table.num_row_groups):
                # Read only the row count from metadata, without decompressing columns
                num_rows = table.metadata.row_group(i).num_rows
                for j in range(num_rows):
                    index.append((str(path), i, j))

        return index

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Retrieve a sample from the dataset lazily (reads from disk on demand).

        Args:
            index: Index of the sample.

        Returns:
            Dictionary containing text and speech_paths or pictos_paths
        """
        file_path, rg_idx, row_idx = self._index[index]

        # Read only the required row group from disk
        rg = pq.ParquetFile(file_path).read_row_group(rg_idx).to_pydict()

        sample = {
            k: torch.tensor(v[row_idx], dtype=torch.long) if "path" not in k else v[row_idx]
            for k, v in rg.items()
            if k != "task"
        }
        return sample

    @property
    @override
    def tasks(self) -> AvailableTasks:
        """Return the task of the dataset."""
        return self._task

    def sanity_check(self, table: pq.ParquetFile) -> None:
        task_name = table.read_row_group(0).to_pydict()["task"][0]
        assert task_name == self._task.value.name, (
            f"Task should be the same: parquet task {task_name}, giving task {self._task.value.name}"
        )

    def split_dataset(self, nb_samples_val: int = 100, shuffle: bool = False) -> "ParquetPantaDataset":
        """Method to split the dataset into two parts, nb_samples_val defines the size of the second part.
        Only the index is manipulated — no data is copied.

        Args:
            nb_samples_val (int, optional): The size of the second part. Defaults to 100.
            shuffle (bool, optional): If we want to shuffle the dataset, be careful on the impact for multi_gpu. Defaults to False.

        Returns:
            ParquetPantaDataset: Return the extracted dataset. Warning the subsampling is done in place for the original pantadataset
        """
        if shuffle:
            random.shuffle(self._index)

        # Split the index in place
        self._index, extracted_index = self._index[:-nb_samples_val], self._index[-nb_samples_val:]

        # No need to process data for the new dataset as the index is already built
        new_dataset = ParquetPantaDataset(parquet_path=extracted_index, task=self.tasks, process_data=False)
        return new_dataset

    def split_dataset_not_in_place(self, nb_samples_val: int = 100) -> "ParquetPantaDataset":
        """Method to split the dataset for train evaluation."""
        extracted_index = deepcopy(self._index[-nb_samples_val:])

        # No need to process data for the new dataset as the index is already built
        new_dataset = ParquetPantaDataset(parquet_path=extracted_index, task=self.tasks, process_data=False)
        return new_dataset


class UnifiedPantaDataset(BasePantaDataset):
    """ Dataset used to merge Panta datasets to a single unified dataset. """
    def __init__(self, datasets: list[PantaDataset], *args, **kwargs) -> None:
        """ Constructor of our unified dataset """
        super().__init__(*args, **kwargs)
        self.datasets: list[PantaDataset] = datasets

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return sum(len(ds) for ds in self.datasets) # Sum of the length of all datasets

    def __getitem__(self, task_idx_pair: tuple[int, int]) -> dict[str, Any]:
        """ 
        Extract one sample from one of the datasets.
        Args:
            task_idx_pair (tuple[int, int]): The index of the dataset and index of the sample.

        Returns:
            dict[str, Any]: Return on sample for a specified dataset and add the task 
        """
        task, idx = task_idx_pair
        output = {**self.datasets[task][idx], "task": self.datasets[task].tasks}
        return output

    def nb_datasets(self) -> int:
        """ Method which returns the numbers of merged datasets

        Returns:
            int: Number of merged datasets
        """
        return len(self.datasets)

    @override
    def tasks(self) -> list[AvailableTasks]:
        """ Return all tasks of the datasets

        Returns:
            list[AvailableTasks]: Available tasks
        """
        return list(set(ds.tasks for ds in self.datasets))
    
    @property
    def total_importance(self) -> int:
        """ Return the sum of the importance of the datasets """
        importance = 0
        for dataset in self.datasets:
            importance += dataset.importance
        return importance

    def __repr__(self) -> str:
        """ Representation of the dataset, all dataset and their sampling ratio"""
        all_importance = self.total_importance
        total_info = ""
        for dataset in self.datasets:
            total_info += f"Dataset {dataset.name}: {dataset.importance}/{all_importance}\n"
        return total_info

    def modality_ratio(self) -> ModalityInfo:
        """ Return the ratio of each modality in the dataset """
        # Build dictionnary based on all modalities
        inputs = {modality: 0 for modality in Modalities}
        outputs = {modality: 0 for modality in Modalities}
        # Total ratio sample
        total_importance = self.total_importance
        for dataset in self.datasets:
            # Iterate over all tasks according to the dataset
            task = dataset.tasks
            for input_modality in task.value.inputs:
                inputs[input_modality] += dataset.importance/total_importance
                if input_modality != Modalities.TEXT: # The text Modality is always used in our approach.
                    inputs[Modalities.TEXT] += dataset.importance/total_importance
            for output_modality in task.value.outputs:
                outputs[output_modality] += dataset.importance/total_importance
                if output_modality != Modalities.TEXT: # The text Modality is always used in our approach.
                    outputs[Modalities.TEXT] += dataset.importance/total_importance
        assert inputs[Modalities.TEXT] > 1 - 1e-5 and inputs[Modalities.TEXT] < 1 + 1e-5  # Sanity check
        assert outputs[Modalities.TEXT] > 1 - 1e-5 and outputs[Modalities.TEXT] < 1 + 1e-5  # Sanity check
        assert all([v <= 1.0  for v in outputs.values()]) 
        assert all([v <= 1.0  for v in inputs.values()])
        return ModalityInfo(inputs=inputs, outputs=outputs)
    
    def compute_dataset_upsampling(self) -> list[float]:
        """ Compute the upsampling ratio to match the ratio of importance for each dataset which sould be greater than one """
        dataset_size = np.array([len(dataset) for dataset in self.datasets]).astype(np.float32) # catch dataset size
        dataset_importance = np.array([dataset.importance for dataset in self.datasets]).astype(np.float32) # catch dataset importance
        dataset_size /= dataset_importance # Normalize by the importance
        dataset_size /= np.max(dataset_size) # Divide by the max to have values between 0 and 1
        final_upsampling = 1/dataset_size # Divide by the ratio to have values higher or equal than 1.
        assert np.all(final_upsampling >= 1) , f"Upsampling ratio should be greater than 1 {final_upsampling}"
        return final_upsampling


        
