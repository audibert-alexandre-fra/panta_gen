""" All collate functions for inference of our model"""
import math
from torch import Tensor
from typing import Any

from panta_gen.data_processing.base_collate import InputModel
from typing_extensions import override

from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWERE_PICTO, PROMPT_INSTRUCT_COPY, PROMPT_INSTRUCT_PICTO2TEXT, PROMPT_INSTRUCT_SPEECH2TEXT, PROMPT_REMOVE_MARKDOWN
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.processor.base_processor import PantaProcessor
import torch
import random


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
                "[IMG]"* len(single_input["pictos_path"])*self.processor.nb_tokens_per_picto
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
            text=[ "[AUDIO]" * math.floor(attention_mask_audio.sum().item() / self.processor.compress_audio_ration)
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


class Text2PictoInstruct:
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
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY[0] + single_input["text"]},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input["text"]},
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
        batch_enc["labels"] = labels

        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = False
        return batch_enc, ground_truth




class PictoToaAllInferInstruct:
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
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_PICTO2TEXT[0]},
                                 {"type": "pictos", "pictos_path": single_input["pictos_path"]}
                            ]
                            },
                        ]

                    )[0]
                for single_input in batch
            ],
            images=[single_input["pictos_path"] for single_input in batch], # images_inputs,
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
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


class SpeechToAllInferInstruct:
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
        all_text = []
        all_audio_features = []
        for single_input in batch:
            text, audio_feature = self.processor.apply_chat_template(
                    inputs = [
                        {"role": "user", 
                            "content": [
                                {"type": "text", "text": PROMPT_INSTRUCT_SPEECH2TEXT[0]},
                                {"type": "audio", "speech_path": single_input["speech_path"]}
                        ]
                        },
                    ]
                )
            all_text.append(text)
            all_audio_features.append(audio_feature)
        # merge input input features for the audio and mask
        dict_audio_features = {}
        dict_audio_features['input_features'] = torch.cat([audio_feature[0]['input_features'] for audio_feature in all_audio_features], dim=0)
        dict_audio_features['attention_mask_audio_encoder'] = torch.cat([audio_feature[0]['attention_mask'] for audio_feature in all_audio_features], dim=0)
        batch_enc = self.processor(
            text=all_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
            padding=True
        )
        batch_enc.update(dict_audio_features)

        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = True
        return batch_enc, ground_truth




class Text2SpeechInstruct:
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
        phrase = "J'ai demandé à la lune .Si tu voulais encore de moi. Elle m'a dit j'ai pas l'habitude. De m'occuper des cas comme ça"
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY[0] + phrase},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": phrase},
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
        batch_enc["labels"] = labels

        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = False
        return batch_enc, ground_truth


class Text2SpeechInstructInferenceFromSingleVoice:
    """ Collate for text as input, and waiting other modalities as output """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor fo our collate function"""
        super().__init__()
        self.processor: PantaProcessor = processor
    
    def __call__(self, batch: list[str], path_to_voice: str, generate_answere: bool=False) -> dict[InputModel, Tensor]:
        """ Build Batch for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples to be merged
            processor (PantaProcessor): PantaProcessor to deal with all modalities
            path_to_voice (str): Path to the voice file

        Returns:
            dict[InputModel, Tensor]: Only text inputs
        """
        # Catch and of generate text
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY[0] + single_input},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input},
                             ]
                            }
                        ]
                    )[0] if not generate_answere else 
                    self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": random.choice(PROMPT_REMOVE_MARKDOWN) + single_input},

                            ]
                            },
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
        batch_enc["labels"] = labels

        ground_truth = {}
        ground_truth["speech"] = [path_to_voice for _ in batch]
        ground_truth["text"] = batch
        batch_enc["generate_text"] = generate_answere
        return batch_enc, ground_truth


class PictoToaAllInferInstructGenerate:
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
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_ANSWERE_PICTO},
                                 {"type": "pictos", "pictos_path": single_input["pictos_path"]}
                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": ""},
                             ]
                            }
                        ]

                    )[0]
                for single_input in batch
            ],
            images=[single_input["pictos_path"] for single_input in batch], # images_inputs,
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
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


class Text2SpeechInstructInferenceNoGenerate:
    """ Collate for text as input, and waiting other modalities as output """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor fo our collate function"""
        super().__init__()
        self.processor: PantaProcessor = processor
    
    def __call__(self, batch: list[str]) -> dict[InputModel, Tensor]:
        """ Build Batch for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples to be merged
            processor (PantaProcessor): PantaProcessor to deal with all modalities
            path_to_voice (str): Path to the voice file

        Returns:
            dict[InputModel, Tensor]: Only text inputs
        """
        # Catch and of generate text
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY[0] + single_input["text"]},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": single_input["text"]},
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
        batch_enc["labels"] = labels

        ground_truth = {}
        ground_truth["speech"] = ["" for _ in batch]
        ground_truth["text"] = batch
        batch_enc["generate_text"] = False
        return batch_enc, ground_truth


class Text2SpeechInstructInferenceGenerate:
    """ Collate for text as input, and waiting other modalities as output """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor fo our collate function"""
        super().__init__()
        self.processor: PantaProcessor = processor
    
    def __call__(self, batch: list[str]) -> dict[InputModel, Tensor]:
        """ Build Batch for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples to be merged
            processor (PantaProcessor): PantaProcessor to deal with all modalities
            path_to_voice (str): Path to the voice file

        Returns:
            dict[InputModel, Tensor]: Only text inputs
        """
        # Catch and of generate text
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                        inputs = [
                            {"role": "user", 
                             "content": [
                                 {"type": "text", "text": PROMPT_REMOVE_MARKDOWN + single_input["text"]},

                            ]
                            },
                            {"role": "assistant", 
                             "content": [
                                 {"type": "text", "text": ""},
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
        batch_enc["labels"] = labels

        ground_truth = {}
        ground_truth["speech"] = ["" for _ in batch]
        ground_truth["text"] = batch
        batch_enc["generate_text"] = True
        return batch_enc, ground_truth
