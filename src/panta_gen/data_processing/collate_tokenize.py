



import math
from typing import Any

from torch import Tensor
import torch

from panta_gen.data_processing.base_collate import InputModel, PantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import TextToPictoCollate, TextToSpeechCollate
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.processor.base_processor import PantaProcessor
from typing_extensions import override
from torch.nn.utils.rnn import pad_sequence


class CollateTrainingTokenize:
    """
    CollateTrainingTokenize: This class is used for training on tokenized data
    """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor of our collate

        Args:
            processor (PantaProcessor): PantaProcessor to deal with all modalities
        """
        self.processor: PantaProcessor = processor
        self.collate = CollatePreTokenizeFunction() # New collate which not used the default collate used initially in available tasks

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
        return self.collate(batch, self.processor)




class CollateForPreTokenize:
    """
    CollateForPreTokenize: This class is udsed to pre-tokenize all inputs_outputs
    """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor of our collate

        Args:
            processor (PantaProcessor): PantaProcessor to deal with all modalities
        """
        self.processor: PantaProcessor = processor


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

        # Called the collate function from the task.
        match all_task[0]:
            case AvailableTasks.TEXT2SPEECH:
                collate = TextToSpeechCollate() # We use the default collate
            case AvailableTasks.SPEECH2TEXT:
                collate = SpeechToTextCollatePreTokenize() # we have to build a different collate because Speech input can't be tokenized
            case AvailableTasks.TEXT2PICTO:
                collate = TextToPictoCollate() # We use the default collate
            case AvailableTasks.PICTO2TEXT:
                collate = PictoToTextCollatePreTokenize() # we have to build a different collate because Picto input can't be tokenized
            case _:
                raise ValueError(f" Task {all_task[0].value.name} is not known") # Should not happen
        return collate(batch, self.processor)


class PictoToTextCollatePreTokenize(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate for pretokenize same as PictoToTextCollate but we not process images and keep list picto

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # Pre-tokenize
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
        batch_enc["task"] = batch[0]["task"]
        # keep path
        batch_enc["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        return batch_enc


class SpeechToTextCollatePreTokenize(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate for pretokenize same as SpeechToTextCollate but the input speech is not process and keep as a path

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # Catch the sampling rate for the audio
        sampling_rate = processor.feature_extractor.sampling_rate
        # Preprocess the audio to obtain the desire sampling rate for our model
        audio = [
            audio_preprocess(single_input["speech_path"], sample_rate_expected=sampling_rate)
            for single_input in batch
        ]
        # Preprocess the feature for the audio. Normaly don't need to specified the sampling rate it is alread good.
        audio_process = processor.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=16000)
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [AUDIO][TEXT][TEXT][TEXT]
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[ "[AUDIO]" * math.floor(attention_mask_audio.sum().item() / processor.compress_audio_ration) + single_input["text"] + eos
                  for single_input, attention_mask_audio in zip(batch, audio_process['attention_mask'])],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Compute labels. In this case BOS / PAD / AUDIO special token should be ignored for the training of the model
        labels = torch.clone(batch_enc["input_ids"])
        labels[
            (labels == processor.tokenizer.pad_token_id) |
            (labels == processor.tokenizer(["[AUDIO]"])["input_ids"][0][1]) |
            (labels == processor.tokenizer.bos_token_id)
        ] = -100
        batch_enc["labels"] = labels
        # Add the audio features for the encoder
        batch_enc["task"] = batch[0]["task"]
        batch_enc["speech_path"] = [str(single_input["speech_path"])
            for single_input in batch
        ] # keep the speech path
        return batch_enc
        
        
class CollatePreTokenizeFunction(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ Take text as input and output speech

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Output should contain, text input, text mask for the llm and / audio input / audio mask for the audio decoder. Label for text and audio.
        """
        keys = list(batch[0].keys())
        inputs = {}
        for key in keys:
            if "attention_mask" in key:
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=0,
                                        padding_side="left",
                                    )
            elif "labels" in key:
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=-100,
                                        padding_side="left",
                                    )
            elif "input_ids" == key:
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=processor.tokenizer.pad_token_id,
                                        padding_side="left",
                                    )
            elif "input_ids_picto" == key:
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=processor.pad_token_id_picto,
                                        padding_side="left",
                                    )
            elif "input_ids_speech" == key:
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=processor.pad_token_id_picto,
                                        padding_side="left",
                                    )
            elif "task" == key:
                inputs[key] = batch[0][key]
            
            elif "speech_path" == key:
                sampling_rate = processor.feature_extractor.sampling_rate
                audio = [
                    audio_preprocess(single_input["speech_path"][0], sample_rate_expected=sampling_rate)
                    for single_input in batch
                ]
                # Preprocess the feature for the audio. Normaly don't need to specified the sampling rate it is alread good.
                audio_process = processor.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=16000)
                audio_process["attention_mask_audio_encoder"] = audio_process.pop("attention_mask")
                inputs['attention_mask_audio_encoder'] = audio_process["attention_mask_audio_encoder"]
                inputs['input_features'] = audio_process['input_features']
            

            elif "pictos_path" == key:
                batch_enc = processor(
                        images=[image
                            for single_input in batch
                            for image in single_input["pictos_path"][0]
                            ], # images_inputs,
                        return_tensors="pt",
                        truncation=True,
                        padding=True
                    )
                inputs.update(batch_enc)
            else:
                raise ValueError(f"{key} not  in collate pre_tokenized")
        return inputs
                                    