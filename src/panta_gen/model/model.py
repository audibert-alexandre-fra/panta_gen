""" Define the Panta Model"""
from copy import deepcopy
from dataclasses import dataclass
import logging
from logging import config
import math
from pathlib import Path
from typing import Any, Iterator, Literal, TypeAlias
from regex import F
from torch import nn
import torch
from transformers import AutoConfig, Ministral3Config, Mistral3Config, Mistral3ForConditionalGeneration, MistralConfig, PixtralVisionConfig, PreTrainedModel, WhisperConfig
from transformers.models.mistral3.modeling_mistral3 import Mistral3CausalLMOutputWithPast
from panta_gen.data_processing.base_dataset import AvailableTasks, ModalityInfo, Modalities, TaskName
from panta_gen.data_processing.dataset import UnifiedPantaDataset
from panta_gen.model.ar_decoder import ArDecoder
from panta_gen.model.panta_encoder import DEFAULT_AUDIO_MODEL, PantaTextGenerator
from torch import LongTensor, FloatTensor
from typing import Any
from safetensors.torch import _remove_duplicate_names, load_model, save_file
from typing_extensions import override
import warnings

# Decoding of decoder_audio in PantaMultiModal.generate (audio_generation_kwargs)
# Greedy (default since 2026-11-12, commit f7c7df04): chosen by listening on grid2_mt checkpoint, same intelligibility as
# sampling, no loop observed up to 1500 tokens, reproducible voice.
AUDIO_GENERATION_GREEDY: dict[str, Any] = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.15}
# Sampling of commit 000708f9 (2026-07-17 to 2026-11-12), also validated: fix the torch seed to make it reproducible
AUDIO_GENERATION_SAMPLING: dict[str, Any] = {
    "do_sample": True, "num_beams": 1, "temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.15
}
# Base types for inputs modalities in the json
Training_type: TypeAlias = Literal[
    "adapter_decoder",
    "encoder_decoder",
    "full_model",
    "full_model_multitask", # same routing as full_model, used by training_fully_sharded_multitask_pre_tokenize.py
    "full_model_multitask_detached", # full_model_multitask + llm frozen up to the highest decoder branch (no llm weight shared between modalities)
]

def build_config_model(config: dict, processor) -> dict:
    config_model = build_config(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
        num_hidden_layers_audio=config["model"]["num_hidden_layers_audio"],
        num_hidden_layers_picto=config["model"]["num_hidden_layers_picto"],
        nb_start_layer_audio_decoder=config["model"]["nb_start_layer_audio_decoder"],
        nb_start_layer_picto_decoder=config["model"]["nb_start_layer_picto_decoder"],
        text_token_id_audio=processor.text_id_token_audio,
        text_token_id_picto=processor.text_id_token_picto,
        vocab_size_audio=processor.vocab_size_audio,
        vocab_size_picto=processor.vocab_size_picto,
        pad_token_id_audio=processor.pad_token_id_audio,
        pad_token_id_picto=processor.pad_token_id_picto,
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]
    )
    return config_model


from copy import deepcopy
from transformers import PretrainedConfig, AutoConfig

class PantaMultiModalConfig(MistralConfig):
    model_type = "panta_multimodal"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # audio encoder
        audio_config = kwargs.get("audio_config")
        if audio_config is not None:
            self.audio_config = WhisperConfig(**audio_config)

        # audio decoder
        audio_decoder = kwargs.get("config_audio_decoder")
        if audio_decoder is not None:
            self.config_audio_decoder = MistralConfig(**audio_decoder)

        # picto decoder
        picto_decoder = kwargs.get("config_picto_decoder")
        if picto_decoder is not None:
            self.config_picto_decoder = MistralConfig(**picto_decoder)

        # --- Text config ---
        text_config = kwargs.get("text_config")
        if text_config is not None:
            self.text_config = MistralConfig(**text_config)

        # --- Vision config ---
        if "vision_config" in kwargs:
            if isinstance(kwargs["vision_config"], dict):
                self.vision_config = PixtralVisionConfig(**kwargs["vision_config"])
            elif isinstance(kwargs["vision_config"], PretrainedConfig):
                self.vision_config = PixtralVisionConfig(**kwargs["vision_config"].to_dict())
    


    

def build_config(
        name_text_model: str,
        name_audio_model: str,
        audio_id_token: int = 24,
        num_hidden_layers_audio: int = 6,
        num_hidden_layers_picto: int = 4,
        vocab_size_audio: int=10_000,
        vocab_size_picto: int=10_000,
        nb_start_layer_audio_decoder: int=-2,
        nb_start_layer_picto_decoder: int=-4,
        text_token_id_audio: int=11,
        text_token_id_picto: int=12,
        pad_token_id_audio: int=0,
        pad_token_id_picto: int=0,
        pad_token_id: int = 11,
        nb_tokens_per_picto: int = 4
        ) -> Ministral3Config:
    """ Build config file for our modèle

    Args:
        name_text_model (str): Name for the text model, should be a mistral domaine
        name_audio_model (str): Name for the audio model encoder, should be a model from the HuggingFace library
        audio_id_token (int, optional): Token id for the llm model. Defaults to 24.
        num_hidden_layers_audio (int, optional): Number of layers for the decoder of the audio domain. Defaults to 6.
        num_hidden_layers_picto (int, optional): Number of layers for the decoder of the picto domain. Defaults to 4.
        vocab_size_audio (int, optional): The size of the vocabulary for the audio domain. Defaults to 10_000.
        vocab_size_picto (int, optional): The size of the vocabulary for the picto domain. Defaults to 10_000.
        nb_start_layer_audio_decoder (int, optional): At which layer to start the audio decoder. Defaults to -2.
        nb_start_layer_picto_decoder (int, optional): At which layer to start the picto decoder. Defaults to -4.
        text_token_id_audio (int, optional): Text token for the audio domain. Defaults to 11.
        text_token_id_picto (int, optional): Text token for the picto domain. Defaults to 12.

    Returns:
        Any: MistralConfig
    """
    # Horrible things: Load the model to catch the config.
    
    model = Mistral3ForConditionalGeneration.from_pretrained(
        name_text_model,
        device_map="auto",
    )
    config = model.config
    del model
    # Add config picto decoder
    config_picto_decoder = deepcopy(config.text_config)
    config_picto_decoder.vocab_size = vocab_size_picto
    config_picto_decoder.num_hidden_layers = num_hidden_layers_picto
    setattr(config, "config_picto_decoder", config_picto_decoder)

    # Add config audio decoder
    config_audio_decoder = deepcopy(config.text_config)
    config_audio_decoder.vocab_size = vocab_size_audio
    config_audio_decoder.num_hidden_layers = num_hidden_layers_audio
    setattr(config, "config_audio_decoder", config_audio_decoder)

    # Add config audio encoder
    audio_config = AutoConfig.from_pretrained(name_audio_model)
    setattr(config, "audio_config", audio_config)

    # Needed attributes for the model
    setattr(config, "audio_config", audio_config)
    setattr(config, "audio_token_id", audio_id_token)
    setattr(config, "nb_start_layer_audio_decoder", nb_start_layer_audio_decoder)
    setattr(config, "nb_start_layer_picto_decoder", nb_start_layer_picto_decoder)
    setattr(config, "text_token_id_audio", text_token_id_audio)
    setattr(config, "text_token_id_picto", text_token_id_picto)
    setattr(config, "pad_token_id_audio", pad_token_id_audio)
    setattr(config, "pad_token_id_picto", pad_token_id_picto)
    setattr(config, "pad_token_id", pad_token_id)
    setattr(config, "nb_tokens_per_picto", nb_tokens_per_picto)
    return config


@dataclass
class PantaMultiModalOutput:
    nb_tasks: int
    text_loss: float | None = None
    audio_loss: float | None = None
    picto_loss: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the dataclass to a dictionary."""
        # Values are added is not None
        output_dict = {}
        for key, value in self.__dict__.items():
            if value is not None:
                output_dict[key] = value
        return output_dict
    
    def compute_avg_loss(self) -> float:
        assert len(self.to_dict()) != self.nb_tasks, " The length of the dict should be equal to the numbers of tasks"
        return sum(value for value in self.to_dict().values()) / len(self.to_dict())
    
    def compute_loss(self, task: AvailableTasks, training_type: Training_type) -> float:
        if training_type == "adapter_decoder" or training_type == "encoder_decoder":
            if task == AvailableTasks.PICTO2TEXT or task == AvailableTasks.SPEECH2TEXT:
                return self.compute_avg_loss()
            elif task == AvailableTasks.TEXT2SPEECH:
                assert self.audio_loss is not None
                return self.audio_loss
            elif task == AvailableTasks.TEXT2PICTO:
                assert self.picto_loss is not None
                return self.picto_loss
            else:
                raise NotImplementedError(f" The current training {task} is not implemented")
        elif training_type == "full_model" or training_type == "full_model_multitask" or training_type == "full_model_multitask_detached":
            # One loss per output modality of the task (the llm is trained through text_loss only for text outputs)
            losses = []
            if Modalities.TEXT_OUTPUT in task.value.outputs:
                assert self.text_loss is not None
                losses.append(self.text_loss)
            if Modalities.SPEECH_OUTPUT in task.value.outputs:
                assert self.audio_loss is not None
                losses.append(self.audio_loss)
            if Modalities.PICTO_OUTPUT in task.value.outputs:
                assert self.picto_loss is not None
                losses.append(self.picto_loss)
            if len(losses) == 0:
                raise NotImplementedError(f" The current training {task} is not implemented")
            return sum(losses) / len(losses)
        else:
            raise NotImplementedError(f" The current training {training_type} is not implemented")

class PantaMultiModal(PreTrainedModel):
    """ Panta Multi Modal model, with text encoder, audio encoder, audio decoder and picto decoder"""
    _supports_sdpa = True
    all_tied_weights_keys = {
        # "text_model.lm_head.weight": "text_model.language_model.embed_tokens.weight",
        "decoder_audio.lm_head.weight": "decoder_audio.model.embed_tokens.weight",
        "decoder_picto.lm_head.weight": "decoder_picto.model.embed_tokens.weight",
    }
    _tied_weights_keys = {
        # "text_model.lm_head.weight": "text_model.language_model.embed_tokens.weight",
        "decoder_audio.lm_head.weight": "decoder_audio.model.embed_tokens.weight",
        "decoder_picto.lm_head.weight": "decoder_picto.model.embed_tokens.weight",
    }
    config_class = PantaMultiModalConfig
    def __init__(self, config: Ministral3Config) -> None:
        super().__init__(config=config)
        self.text_model: PantaTextGenerator = PantaTextGenerator(config)
        # Build Audio decoder
        self.decoder_audio: ArDecoder = ArDecoder(
            config=config.config_audio_decoder,
            nb_start_layer=config.nb_start_layer_audio_decoder,
            text_id_token=config.text_token_id_audio
        )
        # Build Picto decoder
        self.decoder_picto: ArDecoder = ArDecoder(
            config=config.config_picto_decoder,
            nb_start_layer=config.nb_start_layer_picto_decoder,
            text_id_token=config.text_token_id_picto
        )
        self.tie_weights_hand()

    def tie_weights_hand(self) -> None:
        # text
        #self.text_model.lm_head.weight = self.text_model.language_model.embed_tokens.weight
        # audio
        self.decoder_audio.lm_head.weight = self.decoder_audio.model.embed_tokens.weight
        # picto
        self.decoder_picto.lm_head.weight = self.decoder_picto.model.embed_tokens.weight
        
    def init_from_pretrained(self, name_text_model: str, name_audio_model: str) -> None:
        """ Initialise model with weights of pre-trained model

        Args:
            name_text_model (str): Name of the llm
            name_audio_model (str): Name of the audio encoder
        """
        self.text_model.init_from_pretrained(name_text_model=name_text_model, name_audio_model=name_audio_model)
        self.decoder_audio.init_from_pretrained(name_text_model=name_text_model)
        self.decoder_picto.init_from_pretrained(name_text_model=name_text_model)
        self.tie_weights_hand()
    
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> "PantaMultiModal":
        """ Same as PreTrainedModel.from_pretrained, but if the checkpoint has no speech encoder weights (saved while the
        speech input was removed), the speech encoder is initialised with the pre-trained Whisper weights instead of random ones.
        The audio adapter stays randomly initialised in this case. """
        output_loading_info = kwargs.pop("output_loading_info", False)
        model, loading_info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        if any(key.startswith("text_model.audio_encoder.") for key in loading_info["missing_keys"]):
            name_audio_model = getattr(model.config.audio_config, "_name_or_path", None) or DEFAULT_AUDIO_MODEL
            logging.warning(f"No speech encoder weights in the checkpoint, load the pre-trained weights from {name_audio_model}")
            model.text_model.init_audio_encoder_from_pretrained(name_audio_model=name_audio_model)
        if any(key.startswith("text_model.audio_adapter.") for key in loading_info["missing_keys"]):
            logging.warning("No audio adapter weights in the checkpoint, the audio adapter is randomly initialised")
        return (model, loading_info) if output_loading_info else model

    def get_parameter_vision_adapter(self) -> Iterator[nn.parameter.Parameter]:
        """ Return parameters for audio adapter, which links the vision encoder and the text decoder"""
        # It is composed of two part: 1) Multi-modal projector 2) Pooling image
        for param in self.text_model.pooling_image.parameters():
            if param.requires_grad:
                yield param
        for param in self.text_model.multi_modal_projector.parameters():
            if param.requires_grad:
                yield param

    def get_parameter_audio_adapter(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameter of the audio adapter which links audio encoder and text decoder"""
        for param in self.text_model.audio_adapter.parameters():
            if param.requires_grad:
                yield param

    def get_parameter_vision_encoder(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameters of the vision encoder"""
        for param in self.text_model.vision_tower.parameters():
            if param.requires_grad:
                yield param

    def get_parameter_audio_encoder(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameters of the audio encoder"""
        for param in self.text_model.audio_encoder.parameters():
            if param.requires_grad:
                yield param            

    def get_parameter_llm(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameters of the llm"""
        for param in self.text_model.language_model.parameters():
            if param.requires_grad:
                yield param  

    def get_parameter_decoder_audio(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameters of the audio decoder"""
        for param in self.decoder_audio.parameters():
            if param.requires_grad:
                yield param  

    def get_parameter_decoder_vision(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameters of the picto decoder"""
        for param in self.decoder_picto.parameters():
            if param.requires_grad:
                yield param

    @staticmethod
    def _param_groups_weight_decay(params: list[nn.parameter.Parameter], weight_decay: float) -> list[dict]:
        """ Split the parameters into two optimizer groups: weight decay is not applied on the normalizations and
        biases (1D parameters), only on the matrices (linear layers, embeddings)

        Args:
            params (list[nn.parameter.Parameter]): Parameters to optimize
            weight_decay (float): Weight decay applied on the matrices

        Returns:
            list[dict]: Param groups of the optimizer
        """
        params_decay = [param for param in params if param.ndim >= 2]
        params_no_decay = [param for param in params if param.ndim < 2]
        param_groups = []
        if params_decay:
            param_groups.append({"params": params_decay, "weight_decay": weight_decay})
        if params_no_decay:
            param_groups.append({"params": params_no_decay, "weight_decay": 0.0})
        return param_groups

    def _get_optimizers_schedulers(
            self,
            lr: float,
            learning_rate_adapter: float,
            learning_rate_decoder: float,
            weight_decay: float,
            beta1: float,
            beta2: float,
            name_optimizer: str,
            name_scheduler: str,
            nb_steps: int,
            training_type: Training_type,
            min_learning_rate: float,
            modality_info: ModalityInfo,
            nb_warmup_steps: int,
            learning_rate_decoder_audio: float | None = None,
            learning_rate_decoder_picto: float | None = None,
            learning_rate_adapter_audio: float | None = None,
            learning_rate_adapter_picto: float | None = None,
        ) -> tuple[dict[AvailableTasks, list], dict[AvailableTasks, list]]:
        """ Re

        Args:
            lr (float): Learning rate for optimizers
            weight_decay (float): Weight decay
            beta1 (float): Adam/AdamW beta1 (ignored by SGD)
            beta2 (float): Adam/AdamW beta2 (ignored by SGD)
            name_optimizer (str): Name of the optimizer
            name_scheduler (str): Name of the scheduler
            nb_steps (int): Total number of steps
            training_type (Training_type): _description_
            min_learning_rate (float): _description_
            modality_info (ModalityInfo): _description_
            learning_rate_decoder_audio (float | None): lr of the audio decoder, falls back to learning_rate_decoder if None
            learning_rate_decoder_picto (float | None): lr of the picto decoder, falls back to learning_rate_decoder if None
            learning_rate_adapter_audio (float | None): lr of the speech input adapter (audio_adapter), falls back to
                learning_rate_adapter if None
            learning_rate_adapter_picto (float | None): lr of the picto input adapter (multi_modal_projector +
                pooling_image), falls back to learning_rate_adapter if None

        Raises:
            NotImplementedError: Name error if training_type is unknown

        Returns:
            dict[AvailableTasks]: tuple[dict[AvailableTasks, list], dict[AvailableTasks, list]]
        """
        # Training only: training/ is not shipped with the demo branch
        from panta_gen.training.utils import optimizer_constructor, scheduler_constructor
        logging.debug(f"Training type: {training_type}")
        logging.debug("Initializing optimizers and schedulers")
        logging.debug(f" All hyperparamerts, lr={lr}, weight_decay={weight_decay}, beta1={beta1}, beta2={beta2}, name_optimizer={name_optimizer}, name_scheduler={name_scheduler}, nb_steps={nb_steps}, training_type={training_type}, min_learning_rate={min_learning_rate}, modality_info={modality_info}, nb_warmup_steps={nb_warmup_steps}")
        # One lr per decoder head, learning_rate_decoder is the shared fallback
        if learning_rate_decoder_audio is None:
            learning_rate_decoder_audio = learning_rate_decoder
        if learning_rate_decoder_picto is None:
            learning_rate_decoder_picto = learning_rate_decoder
        logging.info(f"lr decoder audio={learning_rate_decoder_audio}, lr decoder picto={learning_rate_decoder_picto}")
        # One lr per input adapter, learning_rate_adapter is the shared fallback (the encoder towers trained in
        # encoder_decoder keep learning_rate_adapter)
        if learning_rate_adapter_audio is None:
            learning_rate_adapter_audio = learning_rate_adapter
        if learning_rate_adapter_picto is None:
            learning_rate_adapter_picto = learning_rate_adapter
        logging.info(f"lr adapter audio={learning_rate_adapter_audio}, lr adapter picto={learning_rate_adapter_picto}")
        # weight decay is set per param group (see _param_groups_weight_decay)
        optimizer_kwargs = {}
        if name_optimizer in ("Adam", "AdamW"):
            optimizer_kwargs["betas"] = (beta1, beta2)
        if training_type == "adapter_decoder":
            # AUDIO INPUT part
            optimizers_tasks = {}
            schedulers_tasks = {}
            params_audio_adapter = list(self.get_parameter_audio_adapter())
            if params_audio_adapter:
                optimizer_adapter_audio = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_audio_adapter, weight_decay), lr=learning_rate_adapter_audio, **optimizer_kwargs
                )
                scheduler_adapter_audio = scheduler_constructor(name_scheduler)(
                    optimizer_adapter_audio, 
                    t_initial=max(math.floor(nb_steps * modality_info.inputs[Modalities.SPEECH_INPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.SPEECH2TEXT] = [optimizer_adapter_audio]
                schedulers_tasks[AvailableTasks.SPEECH2TEXT] = [scheduler_adapter_audio]

            # VISION INPUT Part
            params_vision_adapter = list(self.get_parameter_vision_adapter())
            if params_vision_adapter:
                optimizer_adapter_vision = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_vision_adapter, weight_decay), lr=learning_rate_adapter_picto, **optimizer_kwargs
                )
                scheduler_adapter_vision = scheduler_constructor(name_scheduler)(
                    optimizer_adapter_vision,
                    t_initial=max(math.floor(nb_steps * modality_info.inputs[Modalities.PICTO_INPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.PICTO2TEXT] = [optimizer_adapter_vision]
                schedulers_tasks[AvailableTasks.PICTO2TEXT] = [scheduler_adapter_vision]

            # DECODER AUDIO output
            params_decoder_audio = list(self.get_parameter_decoder_audio())
            if params_decoder_audio:
                optimizers_decoders_audio = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_decoder_audio, weight_decay), lr=learning_rate_decoder_audio, **optimizer_kwargs
                )
                scheduler_decoders_audio = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_audio, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.SPEECH_OUTPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2SPEECH] = [optimizers_decoders_audio]
                schedulers_tasks[AvailableTasks.TEXT2SPEECH] = [scheduler_decoders_audio]
            
            # DECODER PICTO output
            params_decoder_vision = list(self.get_parameter_decoder_vision())
            if params_decoder_vision:
                optimizers_decoders_vision = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_decoder_vision, weight_decay), lr=learning_rate_decoder_picto, **optimizer_kwargs
                )
                scheduler_decoders_vision = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_vision, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.PICTO_OUTPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2PICTO] = [optimizers_decoders_vision]
                schedulers_tasks[AvailableTasks.TEXT2PICTO] = [scheduler_decoders_vision]
        elif training_type == "encoder_decoder":
            optimizers_tasks = {}
            schedulers_tasks = {}

            # Audio encoder input, trained with its adapter (see manage_grad)
            params_audio_encoder = list(self.get_parameter_audio_encoder()) + list(self.get_parameter_audio_adapter())
            if params_audio_encoder:
                optimizer_encoder_audio = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_audio_encoder, weight_decay), lr=learning_rate_adapter, **optimizer_kwargs
                )
                scheduler_encoder_audio = scheduler_constructor(name_scheduler)(
                    optimizer_encoder_audio, 
                    t_initial=max(math.floor(nb_steps * modality_info.inputs[Modalities.SPEECH_INPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.SPEECH2TEXT] = [optimizer_encoder_audio]
                schedulers_tasks[AvailableTasks.SPEECH2TEXT] = [scheduler_encoder_audio]

            # Vision encoder input, trained with its adapter (projector + pooling, see manage_grad)
            params_vision_encoder = list(self.get_parameter_vision_encoder()) + list(self.get_parameter_vision_adapter())
            if params_vision_encoder:
                optimizer_encoder_vision = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_vision_encoder, weight_decay), lr=learning_rate_adapter, **optimizer_kwargs
                )
                scheduler_encoder_vision = scheduler_constructor(name_scheduler)(
                    optimizer_encoder_vision, 
                    t_initial=max(math.floor(nb_steps * modality_info.inputs[Modalities.PICTO_INPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.PICTO2TEXT] = [optimizer_encoder_vision]
                schedulers_tasks[AvailableTasks.PICTO2TEXT] = [scheduler_encoder_vision]

            # Decoder audio output
            params_decoder_audio = list(self.get_parameter_decoder_audio())
            if params_decoder_audio:
                optimizers_decoders_audio = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_decoder_audio, weight_decay), lr=learning_rate_decoder_audio, **optimizer_kwargs
                )
                scheduler_decoders_audio = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_audio, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.SPEECH_OUTPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2SPEECH] = [optimizers_decoders_audio]
                schedulers_tasks[AvailableTasks.TEXT2SPEECH] = [scheduler_decoders_audio]

            # Decoder picto output
            params_decoder_vision = list(self.get_parameter_decoder_vision())
            if params_decoder_vision:
                optimizers_decoders_vision = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_decoder_vision, weight_decay), lr=learning_rate_decoder_picto, **optimizer_kwargs
                )
                scheduler_decoders_vision = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_vision, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.PICTO_OUTPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2PICTO] = [optimizers_decoders_vision]
                schedulers_tasks[AvailableTasks.TEXT2PICTO] = [scheduler_decoders_vision]
        elif training_type == "full_model" or training_type == "full_model_multitask" or training_type == "full_model_multitask_detached":
            # One optimizer/scheduler per trainable module. Each task steps only the modules it trains, so each
            # scheduler is stepped only when its module is updated -> t_initial is scaled by the ratio of these tasks.
            # full_model_multitask: every step contains all the tasks of the mix, so every module is updated (and its
            # scheduler stepped once) at every step -> t_initial = nb_steps for all the schedulers.
            def scheduler_steps(ratio: float) -> int:
                if training_type == "full_model_multitask" or training_type == "full_model_multitask_detached":
                    return nb_steps
                return max(math.floor(nb_steps * ratio), 1)

            optimizers_tasks = {task: [] for task in AvailableTasks}
            schedulers_tasks = {task: [] for task in AvailableTasks}

            # LLM (language model + lm_head): trained by every task with a text output
            params_llm = list(self.get_parameter_llm()) + [param for param in self.text_model.lm_head.parameters() if param.requires_grad]
            if params_llm:
                optimizer_llm = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_llm, weight_decay), lr=lr, **optimizer_kwargs
                )
                scheduler_llm = scheduler_constructor(name_scheduler)(
                    optimizer_llm,
                    t_initial=scheduler_steps(modality_info.outputs[Modalities.TEXT_OUTPUT]),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.TEXT_OUTPUT in task.value.outputs:
                        optimizers_tasks[task].append(optimizer_llm)
                        schedulers_tasks[task].append(scheduler_llm)

            # Picto adapter (picto input: multi_modal_projector + pooling_image): frozen in full_model unless
            # train_input_adapters (manage_grad), then trained by every task with a picto input
            params_vision_adapter = list(self.get_parameter_vision_adapter())
            if params_vision_adapter:
                optimizer_adapter_vision = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_vision_adapter, weight_decay), lr=learning_rate_adapter_picto, **optimizer_kwargs
                )
                scheduler_adapter_vision = scheduler_constructor(name_scheduler)(
                    optimizer_adapter_vision,
                    t_initial=scheduler_steps(modality_info.inputs[Modalities.PICTO_INPUT]),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.PICTO_INPUT in task.value.inputs:
                        optimizers_tasks[task].append(optimizer_adapter_vision)
                        schedulers_tasks[task].append(scheduler_adapter_vision)

            # Audio adapter (speech input): frozen in full_model unless train_input_adapters (manage_grad), then trained
            # by every task with a speech input
            params_audio_adapter = list(self.get_parameter_audio_adapter())
            if params_audio_adapter:
                optimizer_adapter_audio = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_audio_adapter, weight_decay), lr=learning_rate_adapter_audio, **optimizer_kwargs
                )
                scheduler_adapter_audio = scheduler_constructor(name_scheduler)(
                    optimizer_adapter_audio,
                    t_initial=scheduler_steps(modality_info.inputs[Modalities.SPEECH_INPUT]),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.SPEECH_INPUT in task.value.inputs:
                        optimizers_tasks[task].append(optimizer_adapter_audio)
                        schedulers_tasks[task].append(scheduler_adapter_audio)

            # Decoder audio output
            params_decoder_audio = list(self.get_parameter_decoder_audio())
            if params_decoder_audio:
                optimizers_decoders_audio = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_decoder_audio, weight_decay), lr=learning_rate_decoder_audio, **optimizer_kwargs
                )
                scheduler_decoders_audio = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_audio,
                    t_initial=scheduler_steps(modality_info.outputs[Modalities.SPEECH_OUTPUT]),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.SPEECH_OUTPUT in task.value.outputs:
                        optimizers_tasks[task].append(optimizers_decoders_audio)
                        schedulers_tasks[task].append(scheduler_decoders_audio)

            # Decoder picto output
            params_decoder_vision = list(self.get_parameter_decoder_vision())
            if params_decoder_vision:
                optimizers_decoders_vision = optimizer_constructor(name_optimizer)(
                    self._param_groups_weight_decay(params_decoder_vision, weight_decay), lr=learning_rate_decoder_picto, **optimizer_kwargs
                )
                scheduler_decoders_vision = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_vision,
                    t_initial=scheduler_steps(modality_info.outputs[Modalities.PICTO_OUTPUT]),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.PICTO_OUTPUT in task.value.outputs:
                        optimizers_tasks[task].append(optimizers_decoders_vision)
                        schedulers_tasks[task].append(scheduler_decoders_vision)
        else:
            raise NotImplementedError(f"Training type {training_type} not implemented")
        return optimizers_tasks, schedulers_tasks
    
    def get_optimizers_and_schedulers(
        self,
        config: dict,
        dataset_training: UnifiedPantaDataset,
    ) -> tuple[dict[AvailableTasks, list], dict[AvailableTasks, list]]:
        return self._get_optimizers_schedulers(  
            lr=config["training"]["learning_rate"],
            learning_rate_adapter=config["training"]["learning_rate_adapter"],
            learning_rate_decoder=config["training"]["learning_rate_decoder"],
            weight_decay=config["training"]["weight_decay"],
            beta1=config["training"]["beta1"],
            beta2=config["training"]["beta2"],
            name_optimizer=config["training"]["name_optimizer"],
            name_scheduler=config["training"]["name_scheduler"],
            nb_steps=config["training"]["nb_steps"],
            training_type=config["training"]["training_type"],
            min_learning_rate=config["training"]["min_learning_rate"],
            modality_info=dataset_training.modality_ratio(),
            nb_warmup_steps=config["training"]["nb_warmup_steps"],
            learning_rate_decoder_audio=config["training"].get("learning_rate_decoder_audio"),
            learning_rate_decoder_picto=config["training"].get("learning_rate_decoder_picto"),
            learning_rate_adapter_audio=config["training"].get("learning_rate_adapter_audio"),
            learning_rate_adapter_picto=config["training"].get("learning_rate_adapter_picto"),
        )
    
    def forward(
        self,
        training_type: str | None = None,
        task: AvailableTasks | None = None,
        input_ids: LongTensor | None = None,
        attention_mask: LongTensor | None = None,
        pixel_values: FloatTensor | None = None,
        image_sizes: LongTensor | None = None,
        labels: LongTensor | None = None,
        input_features: FloatTensor | None = None,
        attention_mask_audio_encoder: LongTensor | None = None,
        input_ids_picto: LongTensor | None = None,
        attention_mask_picto: LongTensor | None = None,
        labels_picto: LongTensor | None = None,
        labels_speech: LongTensor | None = None,
        attention_mask_audio: LongTensor | None = None,
        input_ids_speech: LongTensor | None = None,
        vision_feature_layer: None | int | list[int] = None,
        **kwargs
    ) -> Any:
        if (training_type == "encoder_decoder" or training_type == "adapter_decoder" or training_type == "full_model" or training_type == "full_model_multitask" or training_type == "full_model_multitask_detached") and (task == AvailableTasks.TEXT2PICTO or task == AvailableTasks.TEXT2SPEECH):
            with torch.no_grad():
                text_output: Mistral3CausalLMOutputWithPast =  self.text_model(
                    training_type=training_type,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_sizes=image_sizes,
                    labels=labels,
                    vision_feature_layer=vision_feature_layer,
                    input_features=input_features,
                    attention_mask_audio_encoder=attention_mask_audio_encoder,
                    **kwargs
                )
        else:
            text_output: Mistral3CausalLMOutputWithPast = self.text_model(
                training_type=training_type,
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                labels=labels,
                vision_feature_layer=vision_feature_layer,
                input_features=input_features,
                attention_mask_audio_encoder=attention_mask_audio_encoder,
                **kwargs
            )
        output_multimodal: PantaMultiModalOutput = PantaMultiModalOutput(nb_tasks=1, text_loss=text_output.loss)
        if input_ids_speech is not None:
            # Extract the hidden space of the text model for audio decoder
            # Exctract layer:
            hidden_text_for_audio_decoder = text_output.hidden_states[self.config.nb_start_layer_audio_decoder - 1]
            # If we have labels for text, we want to extract only generated tokens which have labels different from -100
            if labels is not None:
                hidden_text_for_audio_decoder = hidden_text_for_audio_decoder[labels != -100]
            output_speech: Mistral3CausalLMOutputWithPast = self.decoder_audio(
                input_ids=input_ids_speech,
                attention_mask=attention_mask_audio,
                hidden_states_text=hidden_text_for_audio_decoder,
                labels=labels_speech,
                **kwargs
            )
            output_multimodal.audio_loss = output_speech.loss
            output_multimodal.nb_tasks += 1
        if input_ids_picto is not None:
            hidden_text_for_picto_decoder = text_output.hidden_states[self.config.nb_start_layer_picto_decoder - 1]
            # If we have labels for text, we want to extract only generated tokens which have labels different from -100
            if labels is not None:
                hidden_text_for_picto_decoder = hidden_text_for_picto_decoder[labels != -100]
            output_picto: Mistral3CausalLMOutputWithPast  = self.decoder_picto(
                input_ids=input_ids_picto,
                attention_mask=attention_mask_picto,
                hidden_states_text=hidden_text_for_picto_decoder,
                labels=labels_picto,
                **kwargs
            )
            output_multimodal.picto_loss = output_picto.loss
            output_multimodal.nb_tasks += 1
        return output_multimodal
    
    def save_model_safetensors(self, name_to_save: str, dtype: torch.dtype = torch.float32) -> None:
        """ Save the model, floating point tensors are cast to dtype (fp32 by default: the checkpoints keep the fp32 master
        weights so that a reload/continued training does not lose the updates, only the final model is exported in bf16).
        Same format as safetensors.torch.save_model: shared tensors (tied lm_head) are saved only once, they are re-tied
        at loading (load_model_safetensors is not strict). """
        state_dict = self.state_dict()
        # Remove the duplicates before the cast: after .to(dtype) the tied tensors would not be shared anymore
        for kept_name, to_remove_group in _remove_duplicate_names(state_dict).items():
            for to_remove in to_remove_group:
                del state_dict[to_remove]
        state_dict = {
            key: (value.to(dtype) if value.is_floating_point() else value).contiguous()
            for key, value in state_dict.items()
        }
        save_file(state_dict, Path(f"{name_to_save}.safetensors"))
    
    def load_model_safetensors(self, name_to_load: str) -> tuple[list[str], list[str]]:
        """ Load a checkpoint (not strict: the tied lm_head of the decoders are not saved). Returns (missing, unexpected) keys """
        return load_model(self, Path(f"{name_to_load}.safetensors"), strict=False)
    
    def log_nb_param_model(self):
        param_audio_encoder = sum(p.numel() for p in self.text_model.audio_encoder.parameters()) / 1e6 + sum(p.numel() for p in self.text_model.audio_adapter.parameters()) / 1e6
        param_picto_encoder = sum(p.numel() for p in self.text_model.vision_tower.parameters()) / 1e6 
        param_llm = sum(p.numel() for p in self.text_model.language_model.parameters()) / 1e6
        param_audio_decoder = sum(p.numel() for p in self.decoder_audio.parameters()) / 1e6
        param_picto_decoder = sum(p.numel() for p in self.decoder_picto.parameters()) / 1e6
        all_param = param_audio_encoder + param_picto_encoder + param_llm + param_audio_decoder + param_picto_decoder
        logging.info(f"Number of parameters: {all_param:.2f}M")
        logging.info(f"Number of parameters audio encoder: {param_audio_encoder:.2f}M")
        logging.info(f"Number of parameters picto encoder: {param_picto_encoder:.2f}M")
        logging.info(f"Number of parameters llm: {param_llm:.2f}M")
        logging.info(f"Number of parameters audio decoder: {param_audio_decoder:.2f}M")
        logging.info(f"Number of parameters picto decoder: {param_picto_decoder:.2f}M")

    def log_nb_trainable_param_model(self):
        param_audio_encoder = sum(p.numel() for p in self.text_model.audio_encoder.parameters() if p.requires_grad) / 1e6 + \
                            sum(p.numel() for p in self.text_model.audio_adapter.parameters() if p.requires_grad) / 1e6
        param_picto_encoder = sum(p.numel() for p in self.text_model.vision_tower.parameters() if p.requires_grad) / 1e6
        param_llm = sum(p.numel() for p in self.text_model.language_model.parameters() if p.requires_grad) / 1e6
        param_audio_decoder = sum(p.numel() for p in self.decoder_audio.parameters() if p.requires_grad) / 1e6
        param_picto_decoder = sum(p.numel() for p in self.decoder_picto.parameters() if p.requires_grad) / 1e6
        all_param = param_audio_encoder + param_picto_encoder + param_llm + param_audio_decoder + param_picto_decoder
        logging.info(f"Number of trainable parameters: {all_param:.2f}M")
        logging.info(f"Number of trainable parameters audio encoder: {param_audio_encoder:.2f}M")
        logging.info(f"Number of trainable parameters picto encoder: {param_picto_encoder:.2f}M")
        logging.info(f"Number of trainable parameters llm: {param_llm:.2f}M")
        logging.info(f"Number of trainable parameters audio decoder: {param_audio_decoder:.2f}M")
        logging.info(f"Number of trainable parameters picto decoder: {param_picto_decoder:.2f}M")
    
    def unfreeze_last_layers_audio_encoder(self, nb_layer_to_unfreeze: int = 12) -> None:
        """ Unfreeze the last layer of audio encoder """
        nb_layer = len(self.text_model.audio_encoder.layers)
        for i in range(nb_layer - nb_layer_to_unfreeze, nb_layer):
            self.text_model.audio_encoder.layers[i].requires_grad_(True)
        # The last layer norm
        for param in self.text_model.audio_encoder.layer_norm.parameters():
            param.requires_grad = True
    

    def manage_grad(self, training_type: Training_type, tasks_list: list[AvailableTasks], train_input_adapters: bool = False):
        """ train_input_adapters: only for full_model / full_model_multitask(_detached), also train the input adapters
        (picto: multi_modal_projector + pooling_image, speech: audio_adapter) instead of freezing them. The encoders
        themselves (vision_tower, Whisper) stay frozen. config["training"]["train_input_adapters"], default False. """
        if training_type == 'adapter_decoder':
            # Text 1
            self.text_model.language_model.requires_grad_(False)
            # Audio encoder 2
            if AvailableTasks.SPEECH2TEXT in tasks_list:
                self.text_model.audio_adapter.requires_grad_(True)
            else:
                self.text_model.audio_adapter.requires_grad_(False)
            self.text_model.audio_encoder.requires_grad_(False)
            # Audio decoder 1
            if AvailableTasks.TEXT2SPEECH in tasks_list:
                self.decoder_audio.requires_grad_(True)
            else:
                self.decoder_audio.requires_grad_(False)
            # Picto encoder 3
            if AvailableTasks.PICTO2TEXT in tasks_list:
                self.text_model.multi_modal_projector.requires_grad_(True)
                self.text_model.pooling_image.requires_grad_(True)
            else:
                self.text_model.multi_modal_projector.requires_grad_(False)
                self.text_model.pooling_image.requires_grad_(False)       
            self.text_model.vision_tower.requires_grad_(False)
            # Picto decoder 1
            if  AvailableTasks.TEXT2PICTO in tasks_list:
                self.decoder_picto.requires_grad_(True)
            else:
                self.decoder_picto.requires_grad_(False)

        elif training_type == 'encoder_decoder':
            # Text 1
            self.text_model.language_model.requires_grad_(False)

            # Audio encoder 2
            if AvailableTasks.SPEECH2TEXT in tasks_list:
                self.text_model.audio_adapter.requires_grad_(True)
                self.text_model.audio_encoder.requires_grad_(False)
                self.unfreeze_last_layers_audio_encoder()
            else:
                self.text_model.audio_adapter.requires_grad_(False)
                self.text_model.audio_encoder.requires_grad_(False)

            # Audio decoder 1
            if AvailableTasks.TEXT2SPEECH in tasks_list:
                self.decoder_audio.requires_grad_(True)
            else:
                self.decoder_audio.requires_grad_(False)

            # Picto encoder 2
            if AvailableTasks.PICTO2TEXT in tasks_list:
                self.text_model.multi_modal_projector.requires_grad_(True)
                self.text_model.pooling_image.requires_grad_(True)
                self.text_model.vision_tower.requires_grad_(True)
            else:
                self.text_model.multi_modal_projector.requires_grad_(False)
                self.text_model.pooling_image.requires_grad_(False)
                self.text_model.vision_tower.requires_grad_(False)       

            # Picto decoder 1
            if  AvailableTasks.TEXT2PICTO in tasks_list:
                self.decoder_picto.requires_grad_(True)
            else:
                self.decoder_picto.requires_grad_(False)

        elif training_type == 'full_model' or training_type == 'full_model_multitask' or training_type == 'full_model_multitask_detached':
            # Static requires_grad (FSDP): everything is trainable except the picto encoder (vision tower, projector,
            # pooling) and the speech encoder (Whisper and its audio_adapter): both input encoders are fully frozen.
            # With train_input_adapters, the adapters (projector, pooling, audio_adapter) are trained, the encoders
            # (vision tower, Whisper) stay frozen (torch.no_grad in PantaTextGenerator).
            # The llm is frozen on the fly in the forward (torch.no_grad) for TEXT2PICTO and TEXT2SPEECH.
            self.text_model.language_model.requires_grad_(True)
            self.text_model.lm_head.requires_grad_(True)
            self.text_model.multi_modal_projector.requires_grad_(train_input_adapters)
            self.text_model.pooling_image.requires_grad_(train_input_adapters)
            self.text_model.vision_tower.requires_grad_(False)
            self.text_model.audio_encoder.requires_grad_(False)
            self.text_model.audio_adapter.requires_grad_(train_input_adapters)
            self.decoder_audio.requires_grad_(True)
            self.decoder_picto.requires_grad_(True)
            if training_type == 'full_model_multitask_detached':
                self.freeze_llm_shared_layers()

        else:
            raise NotImplementedError(f" The current training {training_type} is not implemented")

    def nb_llm_shared_layers(self) -> int:
        """ Number of llm layers (from the bottom) shared by several output modalities: the decoders read
        hidden_states[nb_start_layer - 1] (index 0 = embeddings, index k = output of the first k layers), i.e. the output of
        the first num_layers + nb_start_layer layers. Those layers receive the gradients of the text loss and of the
        decoder(s) branched above them: everything up to the highest branch is shared. """
        nb_start_layers = (self.config.nb_start_layer_audio_decoder, self.config.nb_start_layer_picto_decoder)
        assert all(nb_start < 0 for nb_start in nb_start_layers), f"nb_start_layer_*_decoder must be negative, got {nb_start_layers}"
        nb_layers = len(self.text_model.language_model.layers)
        return nb_layers + max(nb_start_layers)

    def freeze_llm_shared_layers(self) -> None:
        """ full_model_multitask_detached: freeze the embeddings and every llm layer up to the highest decoder branch, so
        that no llm weight receives gradients from different output modalities. Only the layers above the highest branch,
        the final norm and the lm_head (text loss only) stay trained, with the decoders (their own loss only). """
        nb_shared = self.nb_llm_shared_layers()
        self.text_model.language_model.embed_tokens.requires_grad_(False)
        for layer in self.text_model.language_model.layers[:nb_shared]:
            layer.requires_grad_(False)
        logging.info(f"full_model_multitask_detached: llm embeddings + layers 0..{nb_shared - 1} frozen, "
                     f"layers {nb_shared}..{len(self.text_model.language_model.layers) - 1} + norm + lm_head trained")

    def set_attn(self) -> None:
        try:
            import flash_attn
            self.text_model.language_model.set_attn_implementation("flash_attention_2")
            self.text_model.vision_tower.set_attn_implementation("flash_attention_2")
            self.decoder_audio.set_attn_implementation("flash_attention_2")
            self.decoder_picto.set_attn_implementation("flash_attention_2")
            logging.info(" Flash attention is set ")
        except:
            logging.info(" Flash attention is NOT set ")
                
    @override
    def generate(
        self,
        processor,
        input_ids: torch.Tensor,
        generate_text: bool,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None=None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask_audio_encoder: torch.Tensor | None = None,
        output_picto: bool = True,
        output_speech: bool = True,
        global_tokens: torch.Tensor = None,
        max_length_text: int = 50,
        max_length_audio: int = 300,
        max_length_picto: int = 50,
        return_generated_text_only: bool=True,
        num_beam: int = 4,
        audio_generation_kwargs: dict[str, Any] | None = None,
    ):
        len_input_sequence = input_ids.size(1)
        output_dict = {}
        if generate_text:
            text_output = self.text_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                input_features=input_features,
                attention_mask_audio_encoder=attention_mask_audio_encoder,
                use_cache=True,    
                return_dict_in_generate=True,
                output_scores=True,
                output_attentions=True,
                output_hidden_states=True,
                max_new_tokens=max_length_text,
                eos_token_id=processor.eos_token_id_text,
                num_beams=num_beam,
                num_return_sequences=1,
            )
            sequences = text_output.sequences  # (batch_size, total_len)

            # Masque d'attention reconstruit proprement sur la séquence complète
            attention_mask_full = (sequences != processor.tokenizer.pad_token_id).long()

            # Un seul forward pass classique (pas de generate) -> plus de souci de beam reordering
            with torch.no_grad():
                full_outputs = self.text_model(
                    input_ids=sequences,
                    attention_mask=attention_mask_full,
                    pixel_values=pixel_values,
                    image_sizes=image_sizes,
                    input_features=input_features,
                    attention_mask_audio_encoder=attention_mask_audio_encoder,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )

            hidden_states_text = torch.stack(full_outputs.hidden_states)
            # shape: (num_layers+1, batch_size, total_len, hidden_dim)

            labels = torch.clone(sequences)
            inst_end_token_id = processor.tokenizer(["[/INST]"])["input_ids"][0][1]
            for i, ids in enumerate(labels):
                inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
                labels[i, :inst_end_pos + 1] = -100
            labels[
                (labels == processor.tokenizer.pad_token_id) |
                (labels == processor.tokenizer.bos_token_id)
            ] = -100
        else:
            hidden_states_text = self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).hidden_states
            sequences = input_ids
            if labels is  None:
                raise ValueError("labels must be provided when generate_text=False")
                labels = torch.clone(input_ids)
                labels[
                    (labels == processor.tokenizer.pad_token_id) |
                    (labels == processor.tokenizer.bos_token_id)
                ] = -100
        output_dict["text"] = sequences
        if output_picto:
            position_text_to_extract = (labels != -100) # Position to extract hidden.
            hidden_state_text_picto_from_decoding = hidden_states_text[self.config.nb_start_layer_picto_decoder -1]  # Extract hidden pos
            hidden_state_text_extracted = hidden_state_text_picto_from_decoding[position_text_to_extract] # Extract only relevant token
            # Build attention mask
            nb_tokens = (position_text_to_extract).sum(dim=1) # Number of tokens to generate for each sample in the batch
            nb_tokens_max = torch.max(nb_tokens) # OK
            attention_mask_text = (torch.arange(nb_tokens_max, device=sequences.device).unsqueeze(0) >= (nb_tokens_max - nb_tokens).unsqueeze(1)).long().to(sequences.device)
            input_ids = (attention_mask_text * self.config.text_token_id_picto)
            input_ids[input_ids != self.config.text_token_id_picto] = processor.pad_token_id_picto
            token_bos = torch.tensor([processor.image_processor.bos_token_id], device=sequences.device).repeat(sequences.shape[0]).reshape(-1, 1)
            input_ids = torch.cat((input_ids, token_bos), dim=1)
            attention_mask = torch.cat((attention_mask_text, torch.ones_like(token_bos, device=sequences.device)), dim=1)
            picto_output = self.decoder_picto.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                hidden_states_text=hidden_state_text_extracted,
                use_cache=True,    
                return_dict_in_generate=True,
                output_scores=True,
                output_attentions=True,
                output_hidden_states=True,
                max_new_tokens=max_length_picto,
                eos_token_id=processor.eos_token_id_picto,
                pad_token_id=processor.pad_token_id_picto,
                # --- Beam search ---
                num_beams=4,                  # Nombre de beams (>1 active le beam search)
                early_stopping=True,          # Stoppe quand tous les beams atteignent EOS
                num_return_sequences=1,       # Combien de séquences retourner (≤ num_beams)
                length_penalty=1,
                no_repeat_ngram_size=2
            )
            output_dict["picto"] = picto_output.sequences
        if output_speech:
            position_text_to_extract = (labels != -100)
            hidden_state_text_audio_from_decoding = hidden_states_text[self.config.nb_start_layer_audio_decoder -1]
            hidden_state_text_extracted = hidden_state_text_audio_from_decoding[position_text_to_extract]

            # Build attention mask
            nb_tokens = (position_text_to_extract).sum(dim=1) # Number of tokens to generate for each sample in the batch
            nb_tokens_max = torch.max(nb_tokens) # OK
            attention_mask_text = (torch.arange(nb_tokens_max, device=sequences.device).unsqueeze(0) >= (nb_tokens_max - nb_tokens).unsqueeze(1)).long().to(sequences.device)
            
            # Build audio input with our custom function
            inputs_ids = processor.audio_tokenizer.preprocess_audio_infer(
                nb_text_token=position_text_to_extract.sum(dim=1),
                global_tokens=global_tokens
            ).to(device=sequences.device).long()
            # Should be good
            attention_mask = (inputs_ids != processor.audio_tokenizer.special_token.PAD).long()
            audio_output = self.decoder_audio.generate(
                input_ids=inputs_ids,
                attention_mask=attention_mask,
                hidden_states_text=hidden_state_text_extracted,
                use_cache=True,    
                return_dict_in_generate=True,
                output_scores=True,
                output_attentions=True,
                output_hidden_states=True,
                max_new_tokens=max_length_audio,
                eos_token_id=processor.eos_token_id_audio,
                pad_token_id=processor.pad_token_id_audio,
                # Greedy by default, AUDIO_GENERATION_SAMPLING for the sampling of commit 000708f9
                **(audio_generation_kwargs if audio_generation_kwargs is not None else AUDIO_GENERATION_GREEDY),
            )
            output_dict["audio"] = {"audio": audio_output.sequences, "global_tokens": global_tokens}
        if return_generated_text_only:
            output_dict["text"] = output_dict["text"][:, len_input_sequence:]
        return output_dict
        


