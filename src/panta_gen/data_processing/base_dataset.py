from enum import Enum
from torch.utils.data import Dataset
from abc import ABC, abstractmethod


class AvailableTasks(Enum):
    TEXT2SPEECH = 1
    SPEECH2TEXT = 2
    TEXT2PICTO = 3
    PICTO2TEXT = 4


class BasePantaDataset(Dataset, ABC):
    @property
    @abstractmethod
    def available_tasks(self) -> list[AvailableTasks]:
        """Return the list of available tasks for this dataset."""
        pass