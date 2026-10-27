""" All collate functions for the training of our model"""
import math
from torch import Tensor
from typing import Any

import torch
from panta_gen.data_processing.base_collate import InputModel, PantaCollate
from typing_extensions import override

from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_PICTO_QUESTION, PROMPT_ANSWER_SPEECH_QUESTION, PROMPT_ANSWER_TEXT_QUESTION, PROMPT_INSTRUCT_COPY_PICTO, PROMPT_INSTRUCT_COPY_SPEECH, PROMPT_INSTRUCT_PICTO2TEXT, PROMPT_INSTRUCT_SPEECH2TEXT, SYSTEM_PROMPT
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.processor.base_processor import PantaProcessor


class TextToPictoCollate(PantaCollate):
    """ Collate for text as input and picto as output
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
            text=[single_input["text_input"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        # Add labels and labes pictos
        labels = {}
        labels["labels"] = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        labels["labels"][
            (labels["labels"] == processor.tokenizer.pad_token_id) |
            (labels["labels"] == processor.tokenizer.bos_token_id)
        ] = -100
        # Encode picto and add special tokens text to have in picto decoding [TEXT][TEXT][PICTO_ID]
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
        batch_enc.update(labels)
        batch_enc["task"] = batch[0]["task"]
        return batch_enc


class PictoToTextCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate take picto and merge it with text for the input of the model.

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
            text=[ "[IMG]" * len(single_input["pictos_path_input"]) * processor.nb_tokens_per_picto + single_input["text_output"] + eos for single_input in batch],
            images=[single_input["pictos_path_input"] for single_input in batch], # images_inputs,
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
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
        return batch_enc


class SpeechToTextCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ Take speech as input and merge the speech to the text as input for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Containing mask for speech encoder, text, features for the speech and labels for the text.
        """
        # Catch the sampling rate for the audio
        sampling_rate = processor.feature_extractor.sampling_rate
        # Preprocess the audio to obtain the desire sampling rate for our model
        audio = [
            audio_preprocess(audio_path=single_input["speech_path_input"], sample_rate_expected=sampling_rate) if not isinstance(single_input["speech_path_input"], list) else
            audio_preprocess(audio_path=single_input["speech_path_input"][1], tar_path=single_input["speech_path_input"][0], sample_rate_expected=sampling_rate)
            for single_input in batch
        ]
        # Preprocess the feature for the audio. Normaly don't need to specified the sampling rate it is alread good.
        audio_process = processor.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=16000)
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [AUDIO][TEXT][TEXT][TEXT]
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[ "[AUDIO]" * math.floor(attention_mask_audio.sum().item() / processor.compress_audio_ration) + single_input["text_output"] + eos
                  for single_input, attention_mask_audio in zip(batch, audio_process['attention_mask'])],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=processor.model_max_length,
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
        audio_process["attention_mask_audio_encoder"] = audio_process.pop("attention_mask")
        batch_enc['attention_mask_audio_encoder'] = audio_process["attention_mask_audio_encoder"]
        batch_enc['input_features'] = audio_process['input_features']
        batch_enc["task"] = batch[0]["task"]
        return batch_enc


class TextToSpeechCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ Take text as input and output speech

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Output should contain, text input, text mask for the llm and / audio input / audio mask for the audio decoder. Label for text and audio.
        """
        # For text as input we only need to add the eos which is missing in base mistral tokenizer
        eos = processor.tokenizer.eos_token
        batch_enc = processor(
            text=[single_input["text_input"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Compute labels for text we only need to remove pad and bos tokens.
        labels = {}
        labels["labels"] = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        labels["labels"][
            (labels["labels"] == processor.tokenizer.pad_token_id) |
            (labels["labels"] == processor.tokenizer.bos_token_id)
        ] = -100
        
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
        return batch_enc



class TextToSpeechCollateFT(PantaCollate):
    def __init__(self, processor: PantaProcessor, audio_token: torch.Tensor) -> None:
        super().__init__()
        self.processor: PantaProcessor = processor
        self.audio_token: torch.Tensor = audio_token


    @override
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ 
        """
        # For text as input we only need to add the eos which is missing in base mistral tokenizer
        eos = self.processor.tokenizer.eos_token
        batch_enc = self.processor(
            text=[single_input["text_input"] + eos for single_input in batch],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        
        # We use our audio tokenizer to process the speech input for our decoder
        tokens = self.processor.audio_tokenizer.process_input(
            nb_text_token=batch_enc["attention_mask"].sum(dim=1),
            audio_paths=[single_input["speech_path_output"] for single_input in batch],
            global_tokens_conditioning=self.audio_token
        )
        # Truncate to the maximum length
        tokens = tokens[:, :self.processor.model_max_length]
        # In our model everything is left padding (or at least should be) the only token for attention is pad
        batch_enc["attention_mask_audio"] = (tokens != self.processor.pad_token_id_audio).long()
        batch_enc["input_ids_speech"] = tokens
        
        # Compute labels for text we only need to remove pad and bos tokens.
        labels = {}
        labels["labels"] = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        labels["labels"][
            (labels["labels"] == self.processor.tokenizer.pad_token_id) |
            (labels["labels"] == self.processor.tokenizer.bos_token_id)
        ] = -100
    
        #  Add labels for speech. We should remove all index below are threshold which should correspond to special tokens
        # and tokens for accoustic representation
        labels_speech = torch.clone(tokens)
        labels_speech[
            (labels_speech < self.processor.audio_tokenizer.min_index_to_predict) &
            (labels_speech != self.processor.audio_tokenizer.special_token.EOS_SEM)
        ] = -100
        labels["labels_speech"] = labels_speech
        batch_enc.update(labels)
        batch_enc["task"] = batch[0]["task"]
        return batch_enc


class PictoToTextInstructCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate take picto and merge it with text for the input of the model.

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [IMG][TEXT][TEXT][TEXT]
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
            images=[single_input["pictos_path_input"] for single_input in batch], # images_inputs,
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
        return batch_enc


class SpeechToTextInstructCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate take picto and merge it with text for the input of the model.

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [IMG][TEXT][TEXT][TEXT]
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
        labels = torch.clone(batch_enc["input_ids"])
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100
        batch_enc["labels"] = labels
        batch_enc["task"] = batch[0]["task"]
        batch_enc.update(dict_audio_features)
        return batch_enc



class TextToSpeechInstructCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ Take text as input and output speech

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Output should contain, text input, text mask for the llm and / audio input / audio mask for the audio decoder. Label for text and audio.
        """
        # For text as input we only need to add the eos which is missing in base mistral tokenizer
        batch_enc = processor(
            text=[
                processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_SPEECH + single_input["text_input"]},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input["text_input"]},
                             ]
                            }
                        ]

                    )[0]
                for single_input in batch
            ],
            max_length=processor.model_max_length,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Compute labels for text we only need to remove pad and bos tokens.
        labels = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100

        # We use our audio tokenizer to process the speech input for our decoder need to build te
        tokens = processor.audio_tokenizer.process_input(
            nb_text_token=(labels != -100).int().sum(dim=1),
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
        batch_enc["labels_speech"] = labels_speech
        batch_enc["labels"] = labels
        batch_enc["task"] = batch[0]["task"]
        return batch_enc



class TextToPictoInstructCollate(PantaCollate):
    """ Collate for text as input and picto as output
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
        batch_enc = processor(
            text=[
                processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_PICTO + single_input["text_input"]},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input["text_input"]},
                             ]
                            }
                        ]

                    )[0]
                for single_input in batch
            ],
            max_length=processor.model_max_length,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Compute labels for text we only need to remove pad and bos tokens.
        labels = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100
        # Encode picto and add special tokens text to have in picto decoding [TEXT][TEXT][PICTO_ID]
        picto_output_encoding = processor.encode_picto(
            images=[single_input["pictos_path_output"] for single_input in batch],
            add_special_text_token=(labels != -100).int().sum(dim=1).tolist()
        )
        batch_enc.update(picto_output_encoding)

        # Add labels and labes pictos
        labels_pictos = torch.clone(batch_enc["input_ids_picto"])
        labels_pictos[
            (labels_pictos == processor.image_processor.pad_token_id) |
            (labels_pictos == processor.image_processor.text_token_id) |
            (labels_pictos == processor.image_processor.bos_token_id)
        ] = -100
        # Ignore padding and text tokens
        batch_enc["labels_picto"] = labels_pictos
        batch_enc["labels"] = labels
        batch_enc["task"] = batch[0]["task"]
        return batch_enc


class TextToSpeechInstructCollateStaticSpeaker(PantaCollate):
    def __init__(self, tokens: Tensor, processor: PantaProcessor) -> None:
        super().__init__()
        self.tokens_speaker = tokens
        self.processor = processor

    @override
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ Take text as input and output speech

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Output should contain, text input, text mask for the llm and / audio input / audio mask for the audio decoder. Label for text and audio.
        """
        # For text as input we only need to add the eos which is missing in base mistral tokenizer
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_SPEECH + single_input["text_input"]},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input["text_input"]},
                             ]
                            }
                        ]

                    )[0]
                for single_input in batch
            ],
            max_length=self.processor.model_max_length,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Compute labels for text we only need to remove pad and bos tokens.
        labels = torch.clone(batch_enc["input_ids"]) # Nothing to change here
        inst_end_token_id = self.processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            # Trouve la position de [/INST]
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100

        # We use our audio tokenizer to process the speech input for our decoder need to build te
        tokens = self.processor.audio_tokenizer.process_input(
            nb_text_token=(labels != -100).int().sum(dim=1),
            audio_paths=[single_input["speech_path_output"] for single_input in batch],
            global_tokens_conditioning=self.tokens_speaker
        )
        # Truncate to the maximum length
        tokens = tokens[:, :self.processor.model_max_length]
        # In our model everything is left padding (or at least should be) the only token for attention is pad
        batch_enc["attention_mask_audio"] = (tokens != self.processor.pad_token_id_audio).long()
        batch_enc["input_ids_speech"] = tokens
        
        #  Add labels for speech. We should remove all index below are threshold which should correspond to special tokens
        # and tokens for accoustic representation
        labels_speech = torch.clone(tokens)
        labels_speech[
            (labels_speech < self.processor.audio_tokenizer.min_index_to_predict) &
            (labels_speech != self.processor.audio_tokenizer.special_token.EOS_SEM)
        ] = -100
        batch_enc["labels_speech"] = labels_speech
        batch_enc["labels"] = labels
        batch_enc["task"] = batch[0]["task"]
        return batch_enc


class PictoToTextPictoSpeechInstructCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate takes as input a pictograms sequence, and try to answere it in all modalities

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # We add special token to have in text decoding [IMG][TEXT][TEXT][TEXT]
        ##### Input Picto, and Output text #####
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
            images=[single_input["pictos_path_input"] for single_input in batch], # take pictograms image as input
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
        return batch_enc


class TextToTextPictoSpeechInstructCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate takes as input a pictograms sequence, and try to answere it in all modalities

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # We add special token to have in text decoding [IMG][TEXT][TEXT][TEXT]
        ##### Input Picto, and Output text #####
        batch_enc = processor(
            text=[
                processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_ANSWER_TEXT_QUESTION + single_input["text_input"]},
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
        return batch_enc


class SpeechToTextPictoSpeechInstructCollate(PantaCollate):
    @override
    def __call__(self, batch: list[dict[str, Any]], processor: PantaProcessor) -> dict[InputModel, Tensor]:
        """ The collate takes as input a speech question, and try to answere it in all modalities

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Depends on the task
        """
        # We add special token to have in text decoding [AUDIO][TEXT][TEXT][TEXT]
        ##### Input Speech, and Output text #####
        all_text = []
        all_audio_features = []
        for single_input in batch:
            text, audio_feature = processor.apply_chat_template(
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
                )
            all_text.append(text)
            all_audio_features.append(audio_feature)
        batch_enc = processor(
            text=all_text,
            return_tensors="pt",
            truncation=True,
            max_length=processor.model_max_length,
            padding=True
        )
        # merge input features for the audio and mask
        batch_enc['input_features'] = torch.cat([audio_feature[0]['input_features'] for audio_feature in all_audio_features], dim=0)
        batch_enc['attention_mask_audio_encoder'] = torch.cat([audio_feature[0]['attention_mask'] for audio_feature in all_audio_features], dim=0)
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
        return batch_enc
