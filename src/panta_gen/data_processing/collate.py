from torch import Tensor
from typing import Any

import torch
from panta_gen.data_processing.base_collate import InputModel, PantaCollate
from typing_extensions import override

from panta_gen.processor.base_processor import PantaProcessor


class TextToPictoCollate(PantaCollate):
    """ Collate for text as input and picto output
    """
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ Build Batch for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples to be merged
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # In Mistral Model we need to add special token. Remove it if not needed
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[single_input["text"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Encode picto and add special tokens text to have in picto decoding [TEXT][TEXT][PICTO_ID]
        picto_output_encoding = processor.encode_picto(
            images=[single_input["pictos_path"] for single_input in batch],
            add_special_text_token=batch_enc['attention_mask'].sum(dim=1).tolist()
        )
        batch_enc.update(picto_output_encoding)

        # Add labels and labes pictos
        labels = {}
        labels["labels"] = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        labels["labels"][
            (labels["labels"] == processor.tokenizer.pad_token_id) |
            (labels["labels"] == processor.tokenizer.bos_token_id)
        ] = -100
        labels_pictos = torch.clone(batch_enc["input_ids_picto"])
        labels_pictos[
            (labels_pictos == processor.image_processor.pad_token_id) |
            (labels_pictos == processor.image_processor.text_token_id) |
            (labels_pictos == processor.image_processor.bos_token_id)
        ] = -100
        # Ignore padding and text tokens
        labels["labels_picto"] = labels_pictos
        batch_enc.update(labels)
        return batch_enc


class PictoToTextCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ Build Batch for picto collate

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [IMG][TEXT][TEXT][TEXT]
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[ "[IMG]"* len(single_input["pictos_path"]) + single_input["text"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        labels = torch.clone(batch_enc["input_ids"])
        labels[
            (labels == processor.tokenizer.pad_token_id) |
            (labels == processor.tokenizer(["[IMG]"])["input_ids"][0][1]) |
            (labels == processor.tokenizer.bos_token_id)
        ] = -100
        batch_enc["labels"] = labels
        return batch_enc
        
        