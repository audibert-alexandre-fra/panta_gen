""" Base class for Panata Processor"""
import os
from pathlib import Path
from typing import Literal
import torch
from torchgen import local
from typing_extensions import override
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_mistral_common import MistralCommonBackend
from panta_gen.processor.image_processor import ImagePreprocessorPanta
from panta_gen.model.panta_encoder import PICTO_ID_TOKEN_INDEX
from torch import nn
from transformers import DacModel


PictoInputMode = Literal["latent", "id"]


class PantaProcessor(ProcessorMixin):
    add_attributes = ["tokenizer", "image_processor"] # Add attributes for constructor processor
    def __init__(
            self,
            audio_tokenizer: DacModel = None,
            model_max_length: int = 2048,
            text_model_name: Literal["mistralai/Ministral-3-8B-Base-2512", "mistralai/Ministral-3-3B-Base-2512", "mistralai/Ministral-3-3B-Instruct-2512"]="mistralai/Ministral-3-3B-Base-2512",
            compress_audio_ration: int = 2, #TODO changer le nom
            nb_tokens_per_picto: int = 4,
            picto_input_mode: PictoInputMode = "latent"
        ) -> None:
        """ Constructor for panta processor

        Args:
            model_max_length (int, optional): _Maximum length of the model for each modalities. Defaults to 2048.
            text_model_name (Literal[&quot;mistralai, optional): LLM model head. Defaults to "mistralai/Ministral-3-8B-Base-2512".
            picto_input_mode (PictoInputMode, optional): How input pictograms are given to the LLM.
                "latent": images encoded by the vision tower ([IMG] tokens + pixel_values).
                "id": one placeholder token per pictogram, replaced by a learned picto id embedding
                (picto_ids_input), no image. Defaults to "latent".
        """
        if picto_input_mode not in ("latent", "id"):
            raise ValueError(f"Unknown picto_input_mode {picto_input_mode}, expected 'latent' or 'id'")
        current_path = Path(__file__).resolve().parent
        self.model_max_length = model_max_length
        # Load tokenizer
        tokenizer = MistralCommonBackend.from_pretrained(
            str(current_path.parent / "pre_trained_weights" / text_model_name),
            model_max_length=model_max_length,
            local_files_only=True
        )
        # Horrible things to make it work
        setattr(tokenizer, "init_kwargs", {"model_max_length": model_max_length})
        # Load image processor, in our case of Mistral it is the same than llm model. Warning to change if needed
        image_processor = ImagePreprocessorPanta(
            model_max_length,
            text_model_name,
        )
        # Call constructor
        self.compress_audio_ration = compress_audio_ration
        self.nb_tokens_per_picto = nb_tokens_per_picto
        self.picto_input_mode = picto_input_mode
        super().__init__(tokenizer=tokenizer, image_processor=image_processor, audio_tokenizer=audio_tokenizer)
    
    def decode_picto(self,
                     tokens: list[torch.Tensor] | list[list[int]],
                     remove_special_token: bool=True,
                     save_image: bool=False,
                     folder_path: str="picto"
        ) -> list[list[int]]:
        """ Function to Decode pictogram from our base vocabulary. 

        Args:
            tokens (list[torch.Tensor] | list[list[int]]): Tokens
            remove_special_token (bool, optional): If we remove special tokens. Defaults to True.
            save_image (bool, optional): Save all batch picto in folder path : Warning remove special token should be set to True. Defaults to False.
            folder_path (str, optional): _description_. Defaults to "picto".

        Returns:
            list[list[int]]: _description_
        """
        if save_image and remove_special_token:
            # Create folder is necessary
            os.makedirs(folder_path, exist_ok=True)
        outputs = []
        # For each sentence build Documents
        for index, text in enumerate(tokens):
            outputs.append(self.image_processor.decode(
                text,
                remove_special_token=remove_special_token,
                save_image=save_image,
                path_to_save=os.path.join(folder_path, f"{index}.png")
            )
        )
        # Return Decoded picto
        return outputs
    
    def encode_picto(
              self,
              images: list[list[str]],
              add_special_text_token: list[int] | None = None
        ) -> list[list[int]]:
        """ Method to transform Picto into a list of id

        Args:
            images (list[list[str]]): list of list of picto id
            add_special_text_token (list[int] | None, optional): Add special token, if we want to add [TEXT] tokens. Defaults to None.

        Returns:
            list[list[int]]: List of list of id
        """
        return self.image_processor.encode_batch(
            images,
            add_special_text_token=add_special_text_token
        )
    
    def format_pictos_input(self, pictos_path: list[str]) -> str:
        """ Text inserted in the prompt in place of the input pictograms

        Args:
            pictos_path (list[str]): Pictograms of one sample ("1234.png" or 1234)

        Returns:
            str: nb_tokens_per_picto [IMG] + [IMG_END] per picto in latent mode, one picto id placeholder per picto in id mode
        """
        if self.picto_input_mode == "latent":
            # One [IMG_END] after each picto: separates the pictos, as Pixtral ends each image with [IMG_END]
            return ("[IMG]" * self.nb_tokens_per_picto + "[IMG_END]") * len(pictos_path)
        return self.picto_id_token * len(pictos_path)

    @property
    def picto_id_token(self) -> str:
        """ Placeholder token of one picto in id mode """
        return self.tokenizer.convert_ids_to_tokens(PICTO_ID_TOKEN_INDEX)

    def encode_picto_ids_input(self, pictos_path: list[list[str]]) -> torch.Tensor:
        """ Picto ids (picto vocabulary) of all the input pictos of the batch, flattened in order (id mode) """
        ids = []
        for pictos in pictos_path:
            for picto in pictos:
                name = Path(str(picto)).name
                ids.append(self.image_processor.picto2id[name if name.endswith(".png") else name + ".png"])
        return torch.tensor(ids, dtype=torch.long)

    @override
    def __call__(self, *args, pictos_input: list[list[str]] | None = None, **kwargs):
        """ Same as ProcessorMixin, pictos_input are the input pictos of each sample: given as images in latent mode,
        as picto_ids_input in id mode """
        if pictos_input is not None and self.picto_input_mode == "latent":
            kwargs["images"] = pictos_input
        batch_enc = super().__call__(*args, **kwargs)
        if pictos_input is not None and self.picto_input_mode == "id":
            batch_enc["picto_ids_input"] = self.encode_picto_ids_input(pictos_input)
        return batch_enc

    def check_latent_picto_mode(self, collate_name: str) -> None:
        """ Raise for collates building [IMG] tokens by hand, they do not support the id mode """
        if self.picto_input_mode != "latent":
            raise NotImplementedError(f"{collate_name} only supports picto_input_mode='latent'")

    def encode_audio(self, paths: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """ Warning it is add token shifting
        """
        return self.audio_tokenizer.encode_with_padding(paths)

    def decode_audio(self, global_tokens, semantic_tokens, save_audio: bool=False, folder_path: str="audio") -> list[list[int]]:
        audios = self.audio_tokenizer.decode_with_padding(global_tokens=global_tokens, semantic_tokens=semantic_tokens)
        if save_audio:
            os.makedirs(folder_path, exist_ok=True)
            for index, audio in enumerate(audios):
                self.audio_tokenizer.save_audio(audio[0], os.path.join(folder_path, f"{index}.wav"))
        return audios
    
    @override
    @classmethod
    def get_attributes(cls: "PantaProcessor") -> list[str]:
        """ Return all attributes of the class"""
        attrs = super().get_attributes()
        attrs.extend(cls.add_attributes)
        return attrs

    @property
    def vocab_size_audio(self) -> int:
        """ Return the size of audio vocabulary

        Returns:
            int: size of the audio vocabulary
        """
        return self.audio_tokenizer.vocab_size
    
    @property
    def text_id_token_audio(self) -> int:
        """ Return the id of the text token in the audio vocabulary """
        return self.audio_tokenizer.text_id_token
    
    @property
    def vocab_size_picto(self) -> int:
        """ Return the size of the picto vocabulary """
        return self.image_processor.vocab_size
    
    @property
    def text_id_token_picto(self) -> int:
        """ Return the id of the text token in the picto vocabulary """
        return self.image_processor.text_token_id
    
    @property
    def pad_token_id_audio(self) -> int:
        """ Return the id of the pad token in the audio vocabulary """
        return self.audio_tokenizer.pad_token_id
    
    @property
    def pad_token_id_picto(self) -> int:
        """ Return the id of the pad token in the picto vocabulary """
        return self.image_processor.pad_token_id

    @property
    def eos_token_id_picto(self) -> int:
        """ Return the id of the eos token in the picto vocabulary """
        return self.image_processor.eos_token_id
    
    @property
    def eos_token_id_audio(self) -> int:
        """ Return the id of the eos token in the audio vocabulary """
        return self.audio_tokenizer.eos_token_id
    
    @property
    def eos_token_id_text(self) -> int:
        """ Return the id of the eos token in the text vocabulary """
        return self.tokenizer.eos_token_id

    @property
    def nb_token_speaker_tokens(self) -> int:
        """ Return the number of speaker tokens """
        return self.audio_tokenizer.nb_speaker_encoding_tokens
    
    def remove_accoutic_token_from_sequence(self, sequence: list[int]) -> list[int]:
        """ Remove the acoustic token from the sequence """
        return self.audio_tokenizer.remove_ac_section(sequence)

    def apply_chat_template(self, inputs: list[dict]) -> str:
        """ Apply chat template to the inputs
        
        Args:
            inputs (list[dict]): List of dict with keys "role" and "content"

        Returns:
            str: Formatted string with chat template
        """
        formatted_inputs = ""
        audio_outputs = []

        for input in inputs:
            role = input["role"]
            content = input["content"]
            ### Sanity check ###
            pictos_count = sum(1 for cp in content if cp["type"] == "pictos")
            if pictos_count > 1:
                raise ValueError("Only one pictos list per message is supported")
            if role not in ["user", "assistant"]:
                raise ValueError(f"Unknown role {role}")
            ###
            if role == "user":
                formatted_inputs += "[INST]"
            for content_part in content:
                if content_part["type"] == "text":
                    formatted_inputs += content_part["text"]
                elif content_part["type"] == "pictos":
                    formatted_inputs += self.format_pictos_input(content_part["pictos_path"])
                else:
                    raise ValueError(f"Unknown content type {content_part['type']}")
            if role == "user":
                formatted_inputs += "[/INST]"
            else:
                formatted_inputs += self.tokenizer.eos_token
        return formatted_inputs, audio_outputs