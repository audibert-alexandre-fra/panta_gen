""" Our dataset module to deal with all modalities"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from panta_gen.data_processing.base_dataset import AvailableTasks, BasePantaDataset, Modalities, ModalityInfo
from panta_gen.data_processing.utils import read_json, resolve_path
from panta_gen.data_processing.utils import resolve_path
from typing_extensions import override
import random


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
            new_dataset_path_absolute_path = Path(dataset_path).resolve().parent
            for i, data in enumerate(new_dataset):
                for single_key in data.keys():
                    if "path" in single_key and isinstance(data[single_key], (str, Path)):
                        new_dataset[i][single_key] = resolve_path(data[single_key], new_dataset_path_absolute_path)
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
    
    def split_dataset(self, ratio_split: float=0.1, shuffle: bool=False) -> "PantaDataset":
        """ Method to split the dataset into two parts, ratio split correspond to the ratio of the second part

        Args:
            ratio_split (float, optional): The ratio of the second part. Defaults to 0.1.
            shuffle: bool, optional: If we want to shuffle the dataset, be carefull on the impact for multi_gpu. Defaults to False.
        Returns:
            PantaDataset: Return the exactacted dataset. Warning the subsampling is done in place for the original pantadataset
        """
        if shuffle:
            random.shuffle(self.dataset)
        # Compute the index of the split
        split_index = int(len(self.dataset) * (1 - ratio_split))
        # Split the dataset
        self.dataset, extracted_dataset = self.dataset[:split_index], self.dataset[split_index:]
        new_dataset = PantaDataset(jsons_path=extracted_dataset, task=self.tasks, process_data=False) # No need to process the data for the new dataset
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
        assert inputs[Modalities.TEXT] == 1 # Sanity check
        assert outputs[Modalities.TEXT] == 1 # Sanity check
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
        assert np.all(final_upsampling >= 1) # Sanity check
        return final_upsampling


        
