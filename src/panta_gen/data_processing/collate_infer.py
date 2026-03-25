""" All collate functions for inference of our model"""
import math
from torch import Tensor
from typing import Any

from panta_gen.data_processing.base_collate import InputModel
from typing_extensions import override

from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.processor.base_processor import PantaProcessor


class TextToAllInfer:
    """ Collate for text as input, and waiting other modalities as output """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor fo our collate function"""
        super().__init__()
        self.processor: PantaProcessor = processor
    
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ Build Batch for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples to be merged
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Only text inputs
        """
        # Catch and of generate text
        eos = self.processor.tokenizer.eos_token
        batch_enc = self.processor(
            text=[single_input["text"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = False
        return batch_enc, ground_truth


class PictoToaAllInfer:
    def __init__(self, processor: PantaProcessor):
        super().__init__()
        self.processor = processor

    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ The collate take picto and merge it with text for the input of the model.

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [IMG][TEXT][TEXT][TEXT]
        batch_enc = self.processor(
            text=[
                "[IMG]"* len(single_input["pictos_path"])*self.processor.nb_tokens_per_picto + self.processor.tokenizer.bos_token
                for single_input in batch
            ],
            images=[single_input["pictos_path"] for single_input in batch], # images_inputs,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = True
        return batch_enc, ground_truth


class SpeechToAllInfer:
    def __init__(self, processor: PantaProcessor):
        super().__init__()
        self.processor = processor

    @override
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ Take speech as input and merge the speech to the text as input for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Containing mask for speech encoder, text, features for the speech and labels for the text.
        """
        # Catch the sampling rate for the audio
        sampling_rate = self.processor.feature_extractor.sampling_rate
        # Preprocess the audio to obtain the desire sampling rate for our model
        audio = [
            audio_preprocess(audio_path=single_input["speech_path"], sample_rate_expected=sampling_rate) if not isinstance(single_input["speech_path"], list) else
            audio_preprocess(audio_path=single_input["speech_path"][1], tar_path=single_input["speech_path"][0], sample_rate_expected=sampling_rate)
            for single_input in batch
        ]
        # Preprocess the feature for the audio. Normaly don't need to specified the sampling rate it is alread good.
        audio_process = self.processor.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=16000)
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [AUDIO][TEXT][TEXT][TEXT]
        batch_enc = self.processor(
            text=[ "[AUDIO]" * math.floor(attention_mask_audio.sum().item() / self.processor.compress_audio_ration) + self.processor.tokenizer.bos_token 
                  for single_input, attention_mask_audio in zip(batch, audio_process['attention_mask'])],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        audio_process["attention_mask_audio_encoder"] = audio_process.pop("attention_mask")
        batch_enc['attention_mask_audio_encoder'] = audio_process["attention_mask_audio_encoder"]
        batch_enc['input_features'] = audio_process['input_features']
        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = True
        return batch_enc, ground_truth

