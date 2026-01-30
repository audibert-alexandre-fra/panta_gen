from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, NamedTuple, TypeAlias

from torch.utils.data import Dataset

from panta_gen.data_processing.collate import PictoToTextCollate, TextToPictoCollate


# Type aliases
NameInput: TypeAlias = Literal[
    "speech_path",
    "text",
    "pictos_path",
]

TaskName: TypeAlias = Literal[
    "text2speech",
    "speech2text",
    "text2picto",
    "picto2text",
]


# NamedTuple for modality processing configuration
class ModalityProcess(NamedTuple):
    name: NameInput
    process: Callable[[Any], Any]


# Utility functions
def identity_function(x: Any) -> Any:
    """Identity function that returns input unchanged."""
    return x


# Enums
class Modalities(Enum):
    """Available data modalities and their processing functions."""
    SPEECH = ModalityProcess(name="speech_path", process=identity_function)
    TEXT = ModalityProcess(name="text", process=identity_function)
    PICTO = ModalityProcess(name="pictos_path", process=identity_function)


# Data classes
@dataclass(frozen=True)
class Tasks:
    """Task configuration with inputs, outputs and collate function."""
    name: TaskName
    inputs: tuple[Modalities, ...]
    outputs: tuple[Modalities, ...]
    collate: Callable = field(default=lambda *args, **kwargs: None)


class AvailableTasks(Enum):
    """Available task definitions."""
    TEXT2SPEECH = Tasks(name="text2speech", inputs=(Modalities.TEXT,), outputs=(Modalities.SPEECH,))
    SPEECH2TEXT = Tasks(name="speech2text", inputs=(Modalities.SPEECH,), outputs=(Modalities.TEXT,))
    TEXT2PICTO = Tasks(name="text2picto", inputs=(Modalities.TEXT,), outputs=(Modalities.PICTO,), collate=TextToPictoCollate())
    PICTO2TEXT = Tasks(name="picto2text", inputs=(Modalities.PICTO,), outputs=(Modalities.TEXT,), collate=PictoToTextCollate())


# Base classes
class BasePantaDataset(Dataset, ABC):
    """Abstract base class for Panta datasets."""

    @property
    @abstractmethod
    def tasks(self) -> AvailableTasks | list[AvailableTasks]:
        """Return the list of available tasks for this dataset."""
        pass
