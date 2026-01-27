from pathlib import Path
from typing import Any

from panta_gen.data_processing.base_dataset import AvailableTasks, BasePantaDataset
from panta_gen.data_processing.utils import read_json, resolve_path


class Text_Speech_Dataset(BasePantaDataset):
    """Dataset for handling text and speech data pairs."""
    
    def __init__(self, json_path: str) -> None:
        """Initialize the dataset from a JSON file.
        
        Args:
            json_path: Path to the JSON file containing the dataset.
        """
        super().__init__()
        self.dataset = read_json(json_path)
        self.dataset_path = Path(json_path).resolve().parent
    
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
        return {
            "text": self.dataset[index]['text'],
            "speech_path": resolve_path(self.dataset[index]['speech_path'], self.dataset_path)
        }
    
    @property
    def available_tasks(self) -> list[AvailableTasks]:
        """Return the list of available tasks for this dataset."""
        return [AvailableTasks.SPEECH2TEXT, AvailableTasks.TEXT2SPEECH]


class Text_Picto_Dataset(BasePantaDataset):
    """Dataset for handling text and pictogram data pairs."""
    
    def __init__(self, json_path: str) -> None:
        """Initialize the dataset from a JSON file.
        
        Args:
            json_path: Path to the JSON file containing the dataset.
        """
        super().__init__()
        self.dataset = read_json(json_path)
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Retrieve a sample from the dataset.
        
        Args:
            index: Index of the sample.
            
        Returns:
            Dictionary containing text and pictos_path.
        """
        return {
            "text": self.dataset[index]['text'],
            "pictos_path": self.dataset[index]['pictos_path']
        }
    
    @property
    def available_tasks(self) -> list[AvailableTasks]:
        """Return the list of available tasks for this dataset."""
        return [AvailableTasks.TEXT2PICTO, AvailableTasks.PICTO2TEXT]