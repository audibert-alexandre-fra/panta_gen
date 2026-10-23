import math
import random
from typing import Any

from timm import task
from torch import Tensor
import torch

from panta_gen.data_processing.base_collate import InputModel, PantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import TextToPictoCollate, TextToPictoInstructCollate, TextToSpeechCollate, TextToSpeechInstructCollate, TextToTextPictoSpeechInstructCollate
from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_PICTO_QUESTION, PROMPT_ANSWER_SPEECH_QUESTION, PROMPT_INSTRUCT_PICTO2TEXT, PROMPT_INSTRUCT_SPEECH2TEXT, SYSTEM_PROMPT
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.processor.base_processor import PantaProcessor
from typing_extensions import override
from torch.nn.utils.rnn import pad_sequence
import logging
import random


class CollateTrainingTokenizeInstruct:
    """
    CollateTrainingTokenize: This class is used for training on tokenized data
    """
    def __init__(self, processor: PantaProcessor, sampling_speaker_token: float=0.0) -> None:
        """ Constructor of our collate

        Args:
            processor (PantaProcessor): PantaProcessor to deal with all modalities
        """
        logging.info(f"sampling_speaker_token value {sampling_speaker_token}")
        self.processor: PantaProcessor = processor
        self.collate = CollatePreTokenizeInstructFunction(sampling_speaker_toker=sampling_speaker_token) # New collate which not used the default collate used initially in available tasks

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




class CollatePreTokenizeInstruct:
    """
    CollatePreTokenizeFunctionInstruct: This class is udsed to pre-tokenize all inputs_outputs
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
                collate = TextToSpeechInstructCollate() # We use the default collate
            case AvailableTasks.SPEECH2TEXT:
                collate = SpeechToTextCollatePreTokenize() # we have to build a different collate because Speech input can't be tokenized
            case AvailableTasks.TEXT2PICTO:
                collate = TextToPictoInstructCollate() # We use the default collate
            case AvailableTasks.PICTO2TEXT:
                collate = PictoToTextCollatePreTokenize() # we have to build a different collate because Picto input can't be tokenized
            case AvailableTasks.TEXT2TEXTPICTOSPEECH:
                collate = TextToTextPictoSpeechInstructCollate()
            case AvailableTasks.PICTO2TEXTPICTOSPEECH:
                collate = PictoToTextPictoSpeechInstructCollatePreTokenize()
            case AvailableTasks.SPEECH2TEXTPICTOSPEECH:
                collate = SpeechToTextPictoSpeechInstructCollatePreTokenize() # Speech input can't be tokenized, the path is kept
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
        batch_enc = processor(
            text=[
                processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_PICTO2TEXT},
                                 {"type": "pictos", "pictos_path": single_input["pictos_path_input"]}
                            ]
                            },
                            {"role": "assistant",
                             "content": [
                                 {"type": "text", "text": single_input["text_output"]},
                             ]
                            }
                        ]

                    )[0]
                for single_input in batch
            ],
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
            padding=True
        )
        labels = torch.clone(batch_enc["input_ids"])
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100
        batch_enc["labels"] = labels
        batch_enc["task"] = batch[0]["task"]
        # keep path
        batch_enc["pictos_path_input"] = [single_input["pictos_path_input"] for single_input in batch]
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
        all_text = []
        all_audio_features = []
        for single_input in batch:
            text, audio_feature =processor.apply_chat_template(
                    inputs = [
                        {"role": "user", 
                            "content": [
                                {"type": "text", "text": PROMPT_INSTRUCT_SPEECH2TEXT},
                                {"type": "audio", "speech_path": single_input["speech_path_input"]}
                        ]
                        },
                        {"role": "assistant",
                            "content": [
                                {"type": "text", "text": single_input["text_output"]},
                            ]
                        }
                    ]
                )
            all_text.append(text)
            all_audio_features.append(audio_feature)
        # merge input input features for the audio and mask
        dict_audio_features = {}
        dict_audio_features['input_features'] = torch.cat([audio_feature[0]['input_features'] for audio_feature in all_audio_features], dim=0)
        dict_audio_features['attention_mask_audio_encoder'] = torch.cat([audio_feature[0]['attention_mask'] for audio_feature in all_audio_features], dim=0)
        batch_enc = processor(
            text=all_text,
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
            padding=True
        )
        # Labels: only the answer (after the last [/INST]) is trained
        labels = torch.clone(batch_enc["input_ids"])
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100
        batch_enc["labels"] = labels
        assert len(batch) == 1, " Suppose that batch is length 1 for pretokenize"
        if isinstance(batch[0]["speech_path_input"], list): # Same type for parquet list[str]
            batch_enc["speech_path_input"] = batch[0]["speech_path_input"]
        else:
            batch_enc["speech_path_input"] = [str(batch[0]["speech_path_input"])]
        batch_enc["task"] = batch[0]["task"]
        return batch_enc
        
        
class CollatePreTokenizeInstructFunction(PantaCollate):
    def __init__(self, sampling_speaker_toker: str):
        self.sampling_speaker_toker = sampling_speaker_toker
        assert self.sampling_speaker_toker >= 0 and self.sampling_speaker_toker <= 1

    def compute_pose_sampling(self, remove_token_pos: None | list, nb_sample: int) -> list:
        if remove_token_pos is not None:
            return remove_token_pos
        else:
            return [0 if random.random() < self.sampling_speaker_toker else 1 for _ in range(nb_sample)]

    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        keys = list(batch[0].keys())
        inputs = {}
        remove_token_pos = None
        for key in keys: # ok
            if "attention_mask" in key and key != "attention_mask_audio":
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=0,
                                        padding_side="left",
                                    )
            elif key == "attention_mask_audio": 
                remove_token_pos = self.compute_pose_sampling(remove_token_pos, len(batch))
                inputs[key] = pad_sequence([single[key] if remove_token_pos[index] else single[key][:-processor.nb_token_speaker_tokens] #remove right which should be 1
                                            for index,single in enumerate(batch)
                                        ],
                        batch_first=True,
                        padding_value=0,
                        padding_side="left",
                    )
            
            elif "labels" in key and key != "labels_speech":
                inputs[key] = pad_sequence([single[key] for single in batch],
                                        batch_first=True,
                                        padding_value=-100,
                                        padding_side="left",
                                    )
            elif "labels_speech" == key:
                remove_token_pos = self.compute_pose_sampling(remove_token_pos, len(batch))
                inputs[key] = pad_sequence([single[key] if remove_token_pos[index] else single[key][processor.nb_token_speaker_tokens:] #remove left which are normally -100
                                            for index, single in enumerate(batch)
                                            ],
                                        batch_first=True,
                                        padding_value=-100,
                                        padding_side="left",
                                    )
            elif "input_ids" == key and key != "input_ids_speech":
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
                remove_token_pos = self.compute_pose_sampling(remove_token_pos, len(batch))
                inputs[key] = pad_sequence([single[key] if remove_token_pos[index] else processor.remove_accoutic_token_from_sequence(single[key])
                                            for index, single in enumerate(batch)
                                            ],
                                        batch_first=True,
                                        padding_value=processor.pad_token_id_audio,
                                        padding_side="left",
                                    )
            elif "task" == key:
                inputs[key] = batch[0][key]
            
            elif "speech_path_input" == key:
                sampling_rate = processor.feature_extractor.sampling_rate
                audio = [
                    audio_preprocess(audio_path=single_input["speech_path_input"][0], sample_rate_expected=sampling_rate) if len(single_input["speech_path_input"]) == 1 else
                    audio_preprocess(audio_path=single_input["speech_path_input"][1], tar_path=single_input["speech_path_input"][0], sample_rate_expected=sampling_rate)
                    for single_input in batch
                ]
                # Preprocess the feature for the audio. Normaly don't need to specified the sampling rate it is alread good.
                audio_process = processor.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=sampling_rate)
                audio_process["attention_mask_audio_encoder"] = audio_process.pop("attention_mask")
                inputs['attention_mask_audio_encoder'] = audio_process["attention_mask_audio_encoder"]
                inputs['input_features'] = audio_process['input_features']
            

            elif "pictos_path_input" == key:
                batch_enc = processor(
                        images=[image
                            for single_input in batch
                            for image in single_input["pictos_path_input"][0]
                            ], # images_inputs,
                        return_tensors="pt",
                        truncation=True,
                        padding=True
                    )
                inputs.update(batch_enc)
            else:
                raise ValueError(f"{key} not  in collate pre_tokenized")
        return inputs


class PictoToTextPictoSpeechInstructCollatePreTokenize(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate for pretokenize same as PictoToTextCollate but we not process images and keep list picto

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        batch_enc = processor(
            text=[
                processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_ANSWER_PICTO_QUESTION},
                                 {"type": "pictos", "pictos_path": single_input["pictos_path_input"]}
                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input["text_output"]},
                             ]
                            }
                        ], system_prompt=SYSTEM_PROMPT

                    )[0]
                for single_input in batch
            ],
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
            padding=True
        )
        labels = {}
        labels["labels"] = torch.clone(batch_enc["input_ids"]) # catch inputs ids
        # catch the end of instruct position due to the fact that it is an instruct model and that we do not want to train
        # The llm model on the instruction
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels["labels"]):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels["labels"][i, :inst_end_pos + 1] = -100

        ##### Output Picto #####
        # Produce only
        picto_output_encoding = processor.encode_picto(
            images=[single_input["pictos_path_output"] for single_input in batch],
            add_special_text_token=(labels["labels"] != -100).sum(dim=1).tolist()
        )
        batch_enc.update(picto_output_encoding)
        labels_pictos = torch.clone(batch_enc["input_ids_picto"])
        labels_pictos[
            (labels_pictos == processor.image_processor.pad_token_id) |
            (labels_pictos == processor.image_processor.text_token_id) |
            (labels_pictos == processor.image_processor.bos_token_id)
        ] = -100
        # Ignore padding and text tokens
        labels["labels_picto"] = labels_pictos

        ##### Output Speech #####
        # We use our audio tokenizer to process the speech input for our decoder
        tokens = processor.audio_tokenizer.process_input(
            nb_text_token=(labels["labels"] != -100).sum(dim=1), # Text the number of real text token for each sample in the batch
            audio_paths=[single_input["speech_path_output"] for single_input in batch]
        )
        # Truncate to the maximum length
        tokens = tokens[:, :processor.model_max_length]
        # In our model everything is left padding (or at least should be) the only token for attention is pad
        batch_enc["attention_mask_audio"] = (tokens != processor.pad_token_id_audio).long()
        batch_enc["input_ids_speech"] = tokens
        
    
        #  Add labels for speech. We should remove all index below are threshold which should correspond to special tokens
        # and tokens for accoustic representation
        labels_speech = torch.clone(tokens)
        labels_speech[
            (labels_speech < processor.audio_tokenizer.min_index_to_predict) &
            (labels_speech != processor.audio_tokenizer.special_token.EOS_SEM)
        ] = -100
        labels["labels_speech"] = labels_speech
        batch_enc.update(labels)
        batch_enc["task"] = batch[0]["task"]
        # Add
        batch_enc["pictos_path_input"] = [single_input["pictos_path_input"] for single_input in batch]
        return batch_enc


class SpeechToTextPictoSpeechInstructCollatePreTokenize(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate for pretokenize same as SpeechToTextPictoSpeechInstructCollate but the input speech is not
        processed and kept as a path (the outputs text / picto / speech are tokenized)

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        assert len(batch) == 1, " Suppose that batch is length 1 for pretokenize"
        batch_enc = processor(
            text=[
                processor.apply_chat_template(
                        inputs = [
                            {"role": "user",
                             "content": [
                                 {"type": "text", "text": PROMPT_ANSWER_SPEECH_QUESTION},
                                 {"type": "audio", "speech_path": single_input["speech_path_input"]}
                            ]
                            },
                            {"role": "assistant",
                             "content": [
                                 {"type": "text", "text": single_input["text_output"]},
                             ]
                            }
                        ], system_prompt=SYSTEM_PROMPT

                    )[0]
                for single_input in batch
            ],
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
            padding=True
        )
        labels = {}
        labels["labels"] = torch.clone(batch_enc["input_ids"]) # catch inputs ids
        # catch the end of instruct position due to the fact that it is an instruct model and that we do not want to train
        # The llm model on the instruction
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels["labels"]):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels["labels"][i, :inst_end_pos + 1] = -100

        ##### Output Picto #####
        # Produce only
        picto_output_encoding = processor.encode_picto(
            images=[single_input["pictos_path_output"] for single_input in batch],
            add_special_text_token=(labels["labels"] != -100).sum(dim=1).tolist()
        )
        batch_enc.update(picto_output_encoding)
        labels_pictos = torch.clone(batch_enc["input_ids_picto"])
        labels_pictos[
            (labels_pictos == processor.image_processor.pad_token_id) |
            (labels_pictos == processor.image_processor.text_token_id) |
            (labels_pictos == processor.image_processor.bos_token_id)
        ] = -100
        # Ignore padding and text tokens
        labels["labels_picto"] = labels_pictos

        ##### Output Speech #####
        # We use our audio tokenizer to process the speech output for our decoder
        tokens = processor.audio_tokenizer.process_input(
            nb_text_token=(labels["labels"] != -100).sum(dim=1), # Text the number of real text token for each sample in the batch
            audio_paths=[single_input["speech_path_output"] for single_input in batch]
        )
        # Truncate to the maximum length
        tokens = tokens[:, :processor.model_max_length]
        # In our model everything is left padding (or at least should be) the only token for attention is pad
        batch_enc["attention_mask_audio"] = (tokens != processor.pad_token_id_audio).long()
        batch_enc["input_ids_speech"] = tokens

        #  Add labels for speech. We should remove all index below are threshold which should correspond to special tokens
        # and tokens for accoustic representation
        labels_speech = torch.clone(tokens)
        labels_speech[
            (labels_speech < processor.audio_tokenizer.min_index_to_predict) &
            (labels_speech != processor.audio_tokenizer.special_token.EOS_SEM)
        ] = -100
        labels["labels_speech"] = labels_speech
        batch_enc.update(labels)
        batch_enc["task"] = batch[0]["task"]
        # Keep the input speech as a path, the features are computed by CollatePreTokenizeInstructFunction
        if isinstance(batch[0]["speech_path_input"], list): # Same type for parquet list[str]
            batch_enc["speech_path_input"] = batch[0]["speech_path_input"]
        else:
            batch_enc["speech_path_input"] = [str(batch[0]["speech_path_input"])]
        return batch_enc
