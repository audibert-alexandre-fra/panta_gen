""" All collate functions for inference of our model"""
from torch import Tensor
from typing import Any

from panta_gen.data_processing.base_collate import InputModel
from typing_extensions import override

from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_PICTO_QUESTION, PROMPT_INSTRUCT_COPY, PROMPT_INSTRUCT_PICTO2TEXT, PROMPT_REMOVE_MARKDOWN
from panta_gen.processor.base_processor import PantaProcessor
import torch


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
        self.processor.check_latent_picto_mode(type(self).__name__)
        batch_enc = self.processor(
            text=[
                "[IMG]"* len(single_input["pictos_path"])*self.processor.nb_tokens_per_picto
                for single_input in batch
            ],
            images=self.processor.picto_images([single_input["pictos_path"] for single_input in batch]), # images_inputs, None in lemma mode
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY + single_input["text_input"]},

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
        batch_enc["labels"] = labels

        ground_truth = {}
        if batch[0].get("speech_path", None) is not None:
            ground_truth["speech"] = [single_input["speech_path"] for single_input in batch]
        if batch[0].get("pictos_path_output", None) is not None:
            ground_truth["pictos_path_output"] = [single_input["pictos_path_output"] for single_input in batch]
        if batch[0].get("text_input", None) is not None:
            ground_truth["text_input"] = [single_input["text_input"] for single_input in batch]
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_PICTO2TEXT},
                                 {"type": "pictos", "pictos_path": single_input["pictos_path"]}
                            ]
                            },
                        ]

                    )[0]
                for single_input in batch
            ],
            images=self.processor.picto_images([single_input["pictos_path"] for single_input in batch]), # images_inputs, None in lemma mode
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY + phrase},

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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY + single_input},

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
                                 {"type": "text", "text": PROMPT_REMOVE_MARKDOWN + single_input},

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
                                 {"type": "pictos", "pictos_path": single_input["pictos_path"]},
                                 {"type": "text", "text": PROMPT_ANSWER_PICTO_QUESTION},
                            ]
                            },

                        ]

                    )[0]
                for single_input in batch
            ],
            images=self.processor.picto_images([single_input["pictos_path"] for single_input in batch]), # images_inputs, None in lemma mode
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
        print(ground_truth["text"])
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY + single_input["text"]},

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
