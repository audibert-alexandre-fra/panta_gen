""" Base class for Panata Processor"""
import math
import os
from pathlib import Path
from typing import Literal
import torch
from torchgen import local
from transformers import AutoProcessor, WhisperFeatureExtractor
from typing_extensions import override
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_mistral_common import MistralCommonBackend
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.image_processor import ImagePreprocessorPanta
from torch import nn
from transformers import DacModel


# Delimiters of the input audio in the instruct template. Mistral has [BEGIN_AUDIO] but no end of audio token:
# the reserved (unused) <SPECIAL_26> stands for it, it is a single token like [IMG_END] for the pictos
BEGIN_AUDIO_TOKEN = "[BEGIN_AUDIO]"
END_AUDIO_TOKEN = "<SPECIAL_26>"


class PantaProcessor(ProcessorMixin):
    #add_attributes = ["image_processor", "feature_extractor", "tokenizer"] # Add attributes for constructor processor
    def __init__(
            self,
            tokenizer=None,
            feature_extractor=None,
            image_processor=None,
            audio_tokenizer: DacModel = None,
            model_max_length: int = 2048,
            text_model_name: Literal["mistralai/Ministral-3-8B-Base-2512", "mistralai/Ministral-3-3B-Base-2512", "mistralai/Ministral-3-3B-Instruct-2512"]="mistralai/Ministral-3-3B-Base-2512",
            speech_model_str: Literal["PantagrueLLM/speech-large-14K", "openai/whisper-large-v3"] = "openai/whisper-large-v3",
            compress_audio_ration: int = 2, #TODO changer le nom
            nb_tokens_per_picto: int = 4,
        ) -> None:
        """ Constructor for panta processor

        Args:
            model_max_length (int, optional): _Maximum length of the model for each modalities. Defaults to 2048.
            text_model_name (Literal[&quot;mistralai, optional): LLM model head. Defaults to "mistralai/Ministral-3-8B-Base-2512".
            speech_model_str (Literal[&quot;PantagrueLLM, optional): Speech model. Defaults to "openai/whisper-large-v3".
        """
        current_path = Path(__file__).resolve().parent
        self.model_max_length = model_max_length
        # Load tokenizer
        if tokenizer is None:
            tokenizer = MistralCommonBackend.from_pretrained(
                str(current_path.parent / "pre_trained_weights" / text_model_name),
                model_max_length=model_max_length,
                local_files_only=True
            )
        # Horrible things to make it work
        setattr(tokenizer, "init_kwargs", {"model_max_length": model_max_length})
        # Load image processor, in our case of Mistral it is the same than llm model. Warning to change if needed
        if image_processor is None:
            image_processor = ImagePreprocessorPanta(
                model_max_length,
                text_model_name,
            )
        # Load speech feature extractor
        if feature_extractor is None:
            match speech_model_str:
                case "PantagrueLLM/speech-large-14K":
                    feature_extractor = AutoProcessor.from_pretrained(speech_model_str, trust_remote_code=True)
                case "openai/whisper-large-v3":
                    feature_extractor = WhisperFeatureExtractor.from_pretrained(str(current_path.parent / "pre_trained_weights" / speech_model_str), local_files_only=True)
                case _:
                    raise ValueError(f"Unknown speech model {speech_model_str}")
        # Call constructor
        self.compress_audio_ration = compress_audio_ration
        self.nb_tokens_per_picto = nb_tokens_per_picto
        self.audio_tokenizer = audio_tokenizer
        super().__init__(tokenizer=tokenizer, image_processor=image_processor, feature_extractor=feature_extractor)
    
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
        #attrs.extend(cls.add_attributes)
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

    def format_pictos_input(self, pictos_path: list[str]) -> str:
        """ Text inserted in the prompt in place of the input pictograms

        Args:
            pictos_path (list[str]): Pictograms of one sample

        Returns:
            str: nb_tokens_per_picto [IMG] + [IMG_END] per picto
        """
        # One [IMG_END] after each picto: separates the pictos, as Pixtral ends each image with [IMG_END]
        return ("[IMG]" * self.nb_tokens_per_picto + "[IMG_END]") * len(pictos_path)

    def apply_chat_template(self, inputs: list[dict], system_prompt: str | None = None) -> str:
        """ Apply chat template to the inputs

        Mistral instruct template: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]answer</s>, the bos token is added
        by the tokenizer.

        The system prompt depends on the task, so it is chosen by the caller with `system_prompt` (None: no system
        prompt). The combo tasks (TEXT2TEXTPICTOSPEECH / PICTO2TEXTPICTOSPEECH / SPEECH2TEXTPICTOSPEECH) use
        SYSTEM_PROMPT (panta_gen.data_processing.prompt_instruct), the auxiliary tasks (copy, transcription,
        translation) use none. A "system" message in inputs is refused, the system prompt must go through
        `system_prompt`. It is masked in the labels (everything up to the last [/INST] is ignored by the collates).

        Args:
            inputs (list[dict]): List of dict with keys "role" ("user" or "assistant") and "content"
            system_prompt (str | None): System prompt added at the beginning of the conversation, None for no system prompt

        Raises:
            ValueError: Unknown role, "system" role, or more than one audio / pictos list in a message

        Returns:
            str: Formatted string with chat template
        """
        formatted_inputs = "" if system_prompt is None else "[SYSTEM_PROMPT]" + system_prompt + "[/SYSTEM_PROMPT]"
        audio_outputs = []

        for input in inputs:
            role = input["role"]
            content = input["content"]
            single_audio_output = {}
            ### Sanity check ###
            audio_count = sum(1 for cp in content if cp["type"] == "audio")
            pictos_count = sum(1 for cp in content if cp["type"] == "pictos")
            if audio_count > 1:
                raise ValueError("Only one audio per message is supported")
            if pictos_count > 1:
                raise ValueError("Only one pictos list per message is supported")
            if role == "system":
                raise ValueError("The system prompt can not be given in inputs, use the system_prompt argument")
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
                elif content_part["type"] == "audio":
                    if isinstance(content_part["speech_path"], list)  and len(content_part["speech_path"]) == 2:
                        audio = audio_preprocess(audio_path=content_part["speech_path"][1], tar_path=content_part["speech_path"][0], sample_rate_expected=self.feature_extractor.sampling_rate)
                    else:
                        audio = audio_preprocess(audio_path=content_part["speech_path"], sample_rate_expected=self.feature_extractor.sampling_rate)
                    single_audio_output = self.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=self.feature_extractor.sampling_rate)
                    nb_audio_tokens = math.floor(single_audio_output["attention_mask"].sum().item() / self.compress_audio_ration)
                    formatted_inputs += BEGIN_AUDIO_TOKEN + "[AUDIO]" * nb_audio_tokens + END_AUDIO_TOKEN
                else:
                    raise ValueError(f"Unknown content type {content_part['type']}")
            if role == "user":
                formatted_inputs += "[/INST]"
            else:
                formatted_inputs += self.tokenizer.eos_token
            if single_audio_output:
                audio_outputs.append(single_audio_output)
        return formatted_inputs, audio_outputs


    def save_pretrained(self, save_directory, **kwargs):
        if self.audio_tokenizer is not None:
            self.audio_tokenizer.save_pretrained(
                os.path.join(save_directory, "audio_tokenizer")
            )
        return super().save_pretrained(save_directory, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        kwargs["image_processor"] = ImagePreprocessorPanta.from_pretrained(pretrained_model_name_or_path,
            local_files_only=kwargs.get("local_files_only", False),
            token=kwargs.get("token", None),
        )
        audio_tokenizer = BiCodecPantaTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            #os.path.join(pretrained_model_name_or_path, "audio_tokenizer"),
            local_files_only=kwargs.get("local_files_only", False),
            token=kwargs.get("token", None),
            low_cpu_mem_usage=kwargs.get("low_cpu_mem_usage", False),
            subfolder='audio_tokenizer'
        )
        audio_tokenizer.eval()
        forced_tokenizer = MistralCommonBackend.from_pretrained(
            pretrained_model_name_or_path,
            local_files_only=kwargs.get("local_files_only", False),
            token=kwargs.get("token", None),
        )
        kwargs["tokenizer"] = forced_tokenizer
        kwargs["audio_tokenizer"] = audio_tokenizer
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        return processor
    
    def __repr__(self):
        # The default repr prints the tokenizer, whose added_tokens_decoder is not implemented by MistralCommonBackend
        # (NotImplementedError): transformers calls it while loading
        return f"{self.__class__.__name__}(nb_tokens_per_picto={self.nb_tokens_per_picto}, model_max_length={self.model_max_length})"

    def to_dict(self):
        import copy
        output = super().to_dict()
        data = output.pop("audio_tokenizer", None)
        excluded = {"tokenizer", "image_processor", "feature_extractor", "audio_tokenizer"}
        for k, v in self.__dict__.items():
            if k in excluded:
                continue
            output[k] = copy.deepcopy(v)
        return output
