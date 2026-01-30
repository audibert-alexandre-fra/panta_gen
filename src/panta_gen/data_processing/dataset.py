from pathlib import Path
from typing import Any

from panta_gen.data_processing.base_dataset import AvailableTasks, BasePantaDataset
from panta_gen.data_processing.utils import read_json, resolve_path
from panta_gen.data_processing.utils import resolve_path
from typing_extensions import override

class PantaDataset(BasePantaDataset):
    """Dataset for handling text and speech data pairs."""
    
    def __init__(self, jsons_path: list[str], task: AvailableTasks) -> None:
        """Initialize the dataset from a JSON file.
        
        Args:
            json_path: Path to the JSON file containing the dataset.
        """
        super().__init__()
        self.dataset = self.init_dataset(jsons_path=jsons_path)
        self._task = task
    
    def init_dataset(self, jsons_path: list[str]):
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
                if 'path' in list(data.keys()):
                    for single_key in data.keys():
                        new_dataset[i][single_key] = resolve_path(data[single_key], new_dataset_path_absolute_path)
            datasets.extend(new_dataset)
        return datasets

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Retrieve a sample from the dataset.
        
        Args:
            index: Index of the sample.
            
        Returns:
            Dictionary containing text and speech_path in Paths form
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
        """Return the list of available tasks for this dataset."""
        return self._task


class UnifiedPantaDataset(BasePantaDataset):
    def __init__(self, datasets: list[PantaDataset]):
        self.datasets = datasets

    def __len__(self):
        return sum(len(ds) for ds in self.datasets)

    def __getitem__(self, task_idx_pair):
        task, idx = task_idx_pair
        output = {**self.datasets[task][idx], "task": self.datasets[task].tasks}
        return output
    def nb_tasks(self):
        return len(self.datasets)

    @override
    def tasks(self) -> list[AvailableTasks]:
        return [ds.tasks for ds in self.datasets]