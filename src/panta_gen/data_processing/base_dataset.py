""" Base class for Panta datasets."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, NamedTuple, TypeAlias
from torch.utils.data import Dataset
from panta_gen.data_processing.base_collate import PantaCollate
from panta_gen.data_processing.collate import PictoToTextCollate, PictoToTextInstructCollate, PictoToTextPictoSpeechInstructCollate, SpeechToTextPictoSpeechInstructCollate, SpeechToTextInstructCollate, TextToPictoCollate, SpeechToTextCollate, TextToPictoInstructCollate, TextToSpeechCollate, TextToSpeechInstructCollate, TextToTextPictoSpeechInstructCollate


# Base types for inputs modalities in the json
NameInput: TypeAlias = Literal[
    "speech_path_input",
    "speech_path_output",
    "text_input",
    "text_output",
    "pictos_path_input",
    "pictos_path_output"
]

# Type name for task
TaskName: TypeAlias = Literal[
    "text2speech",
    "speech2text",
    "text2picto",
    "picto2text",
    "picto2textpictospeech",
    "text2textpictospeech",
    "speech2textpictospeech"
]


# NamedTuple for modality processing configuration
class ModalityProcess(NamedTuple):
    name: NameInput
    process: Callable[[Any], Any]


# Utility functions / Should be useless at the end
def identity_function(x: Any) -> Any:
    """Identity function that returns input unchanged."""
    return x


def no_collate(*args: Any, **kwargs: Any) -> None:
    """Placeholder collate for tasks without a (non-instruct) collate.
    Must be a module-level function (not a lambda): AvailableTasks members are pickled by value
    in Python 3.11 (e.g. when sent back from DataLoader workers), so every field has to be picklable."""
    return None


# Enums
class Modalities(Enum):
    """Available data modalities and their processing functions. TODO: could be remove if processing is not needed."""
    SPEECH_INPUT = ModalityProcess(name="speech_path_input", process=identity_function)
    SPEECH_OUTPUT = ModalityProcess(name="speech_path_output", process=identity_function)
    TEXT_INPUT = ModalityProcess(name="text_input", process=identity_function)
    TEXT_OUTPUT = ModalityProcess(name="text_output", process=identity_function)
    PICTO_INPUT = ModalityProcess(name="pictos_path_input", process=identity_function)
    PICTO_OUTPUT = ModalityProcess(name="pictos_path_output", process=identity_function)



@dataclass(frozen=True)
class Tasks:
    """Task configuration with inputs, outputs and collate function."""
    name: TaskName
    inputs: tuple[Modalities, ...]
    outputs: tuple[Modalities, ...]
    collate: PantaCollate = field(default=no_collate)
    collate_instruct: PantaCollate = field(default=no_collate)


class AvailableTasks(Enum):
    """Available task definitions."""
    TEXT2SPEECH = Tasks(name="text2speech", inputs=(Modalities.TEXT_INPUT,), outputs=(Modalities.SPEECH_OUTPUT,),  collate=TextToSpeechCollate, collate_instruct=TextToSpeechInstructCollate)
    SPEECH2TEXT = Tasks(name="speech2text", inputs=(Modalities.SPEECH_INPUT,), outputs=(Modalities.TEXT_OUTPUT,), collate=SpeechToTextCollate, collate_instruct=SpeechToTextInstructCollate)
    TEXT2PICTO = Tasks(name="text2picto", inputs=(Modalities.TEXT_INPUT,), outputs=(Modalities.PICTO_OUTPUT,), collate=TextToPictoCollate, collate_instruct=TextToPictoInstructCollate)
    PICTO2TEXT = Tasks(name="picto2text", inputs=(Modalities.PICTO_INPUT,), outputs=(Modalities.TEXT_OUTPUT,), collate=PictoToTextCollate, collate_instruct=PictoToTextInstructCollate)
    PICTO2TEXTPICTOSPEECH = Tasks(name="picto2textpictospeech", inputs=(Modalities.PICTO_INPUT,), outputs=(Modalities.TEXT_OUTPUT, Modalities.PICTO_OUTPUT, Modalities.SPEECH_OUTPUT), collate=no_collate, collate_instruct=PictoToTextPictoSpeechInstructCollate)
    TEXT2TEXTPICTOSPEECH = Tasks(name="text2textpictospeech", inputs=(Modalities.TEXT_INPUT,), outputs=(Modalities.TEXT_OUTPUT, Modalities.PICTO_OUTPUT, Modalities.SPEECH_OUTPUT), collate=no_collate, collate_instruct=TextToTextPictoSpeechInstructCollate)
    SPEECH2TEXTPICTOSPEECH = Tasks(name="speech2textpictospeech", inputs=(Modalities.SPEECH_INPUT,), outputs=(Modalities.TEXT_OUTPUT, Modalities.PICTO_OUTPUT, Modalities.SPEECH_OUTPUT), collate=no_collate, collate_instruct=SpeechToTextPictoSpeechInstructCollate)


# Global dictionnary to map TaskName with AvailableTasks
dict_task_name_available_task: dict[TaskName, AvailableTasks] = {
    task.value.name: task
    for task in AvailableTasks
}


dict_available_task_task_name : dict[AvailableTasks, TaskName] = {
    value: key for key, value in dict_task_name_available_task.items()
}


# Base classes
class BasePantaDataset(Dataset, ABC):
    """Abstract base class for Panta datasets."""

    @property
    @abstractmethod
    def tasks(self) -> AvailableTasks | list[AvailableTasks]:
        """Return the list of available tasks for this dataset."""
        pass


# Utility classe which will give the ratio of the number of samples for each 
# Modalities depending of if the modality is used as input or output
@dataclass
class ModalityInfo:
    inputs: dict[Modalities, float]
    outputs: dict[Modalities, float]