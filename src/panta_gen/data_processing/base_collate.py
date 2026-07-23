"""
PantaCollate: This module implement the base function for all collate functions
"""
from abc import ABC, abstractmethod
from typing import Literal, TypeAlias, Any

from torch import Tensor
from transformers import ProcessorMixin
#from panta_gen.processor.base_processor import ProcessorMixin


# Input modalities for the model
InputModel: TypeAlias = Literal[
    "input_ids", #
    "attention_mask", #
    "pixel_values",
    "image_sizes", 
    "input_ids_picto",#
    "attention_mask_picto",#
    "labels",#
    "labels_picto",#
    "attention_mask_audio_encoder",#
    'input_features',
    "labels_speech",#
    "attention_mask_audio",#
    "input_ids_speech",#
    "task"#
]


class GroupedPantaCollate:
    """
    GroupedPantaCollate: This class class is the collate function which should be used in the dataloader
    """
    def __init__(self, processor: ProcessorMixin) -> None:
        """ Constructor of our collate

        Args:
            processor (ProcessorMixin): ProcessorMixin to deal with all modalities
        """
        self.processor: ProcessorMixin = processor
        
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ Collate function . Only one task at time. The collate function is choiced is defined inside the batch

        Args:    
            batch (list[dict[str, Any]]): List of samples            

        Returns:        
            dict[str, Tensor]: Collated samples
        """
        # Sanity check
        all_task = []
        for b in batch:
            all_task.append(b["task"])
        assert all(x == all_task[0] for x in all_task), "Only one type of task"
        # Called the collate function from the task
        return all_task[0].value.collate()(batch, self.processor)


class GroupedPantaCollateInstruct:
    """
    GroupedPantaCollate: This class class is the collate function which should be used in the dataloader
    """
    def __init__(self, processor: ProcessorMixin) -> None:
        """ Constructor of our collate

        Args:
            processor (ProcessorMixin): ProcessorMixin to deal with all modalities
        """
        self.processor: ProcessorMixin = processor
        
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ Collate function . Only one task at time. The collate function is choiced is defined inside the batch

        Args:    
            batch (list[dict[str, Any]]): List of samples            

        Returns:        
            dict[str, Tensor]: Collated samples
        """
        # Sanity check
        all_task = []
        for b in batch:
            all_task.append(b["task"])
        assert all(x == all_task[0] for x in all_task), "Only one type of task"
        # Called the collate function from the task
        return all_task[0].value.collate_instruct()(batch, self.processor)


class PantaCollate(ABC):
    """ Abastact class for all task in panta collate

    Args:
        ABC (_type_): Abatract Class for panta collate

    Raises:
        NotImplementedError: _description_
    """
    @abstractmethod
    def __call__(self, batch: list[dict[str, Any]], processor: ProcessorMixin) -> dict[InputModel, Tensor]:
        raise NotImplementedError