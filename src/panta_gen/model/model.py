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
from transformers import Ministral3Config, Mistral3Config, Mistral3ForConditionalGeneration, MistralConfig, PixtralVisionConfig, PreTrainedModel
from transformers.models.mistral3.modeling_mistral3 import Mistral3CausalLMOutputWithPast
from panta_gen.data_processing.base_dataset import AvailableTasks, ModalityInfo, Modalities, TaskName
from panta_gen.data_processing.dataset import UnifiedPantaDataset
from panta_gen.model.ar_decoder import ArDecoder
from panta_gen.model.panta_encoder import PantaTextGenerator
from torch import LongTensor, FloatTensor
from typing import Any
from safetensors import safe_open
from safetensors.torch import _remove_duplicate_names, load_model, save_file
from panta_gen.training.utils import optimizer_constructor, scheduler_constructor
from typing_extensions import override
import warnings
# Base types for inputs modalities in the json
Training_type: TypeAlias = Literal[
    "adapter_decoder",
    "encoder_decoder",
    "full_model",
]

def build_config_model(config: dict, processor) -> dict:
    config_model = build_config(
        name_text_model=config["model"]["text_model"]["name"],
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
        nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"],
        picto_input_mode=processor.picto_input_mode
    )
    return config_model


from copy import deepcopy
from transformers import PretrainedConfig

class PantaMultiModalConfig(MistralConfig):
    model_type = "panta_multimodal"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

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
        nb_tokens_per_picto: int = 4,
        picto_input_mode: str = "latent"
        ) -> Ministral3Config:
    """ Build config file for our modèle

    Args:
        name_text_model (str): Name for the text model, should be a mistral domaine
        audio_id_token (int, optional): Token id for the llm model. Defaults to 24.
        num_hidden_layers_audio (int, optional): Number of layers for the decoder of the audio domain. Defaults to 6.
        num_hidden_layers_picto (int, optional): Number of layers for the decoder of the picto domain. Defaults to 4.
        vocab_size_audio (int, optional): The size of the vocabulary for the audio domain. Defaults to 10_000.
        vocab_size_picto (int, optional): The size of the vocabulary for the picto domain. Defaults to 10_000.
        nb_start_layer_audio_decoder (int, optional): At which layer to start the audio decoder. Defaults to -2.
        nb_start_layer_picto_decoder (int, optional): At which layer to start the picto decoder. Defaults to -4.
        text_token_id_audio (int, optional): Text token for the audio domain. Defaults to 11.
        text_token_id_picto (int, optional): Text token for the picto domain. Defaults to 12.
        picto_input_mode (str, optional): "latent" (vision tower) or "id" (picto id embedding). Defaults to "latent".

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

    # Needed attributes for the model
    setattr(config, "audio_token_id", audio_id_token)
    setattr(config, "nb_start_layer_audio_decoder", nb_start_layer_audio_decoder)
    setattr(config, "nb_start_layer_picto_decoder", nb_start_layer_picto_decoder)
    setattr(config, "text_token_id_audio", text_token_id_audio)
    setattr(config, "text_token_id_picto", text_token_id_picto)
    setattr(config, "pad_token_id_audio", pad_token_id_audio)
    setattr(config, "pad_token_id_picto", pad_token_id_picto)
    setattr(config, "pad_token_id", pad_token_id)
    setattr(config, "nb_tokens_per_picto", nb_tokens_per_picto)
    setattr(config, "picto_input_mode", picto_input_mode)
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
    
    def compute_loss(self, task: AvailableTasks, training_type: Training_type, weights: dict[str, float] | None = None) -> float:
        """ Loss of the task. In full_model, (weighted) mean of the losses of the output modalities of the task.

        Args:
            weights (dict[str, float] | None): weight per loss ("text_loss", "audio_loss", "picto_loss"), only used in
                full_model. None = plain mean.
        """
        if training_type == "adapter_decoder" or training_type == "encoder_decoder":
            if task == AvailableTasks.PICTO2TEXT:
                return self.compute_avg_loss()
            elif task == AvailableTasks.TEXT2SPEECH:
                assert self.audio_loss is not None
                return self.audio_loss
            elif task == AvailableTasks.TEXT2PICTO:
                assert self.picto_loss is not None
                return self.picto_loss
            else:
                raise NotImplementedError(f" The current training {task} is not implemented")
        elif training_type == "full_model":
            # One loss per output modality of the task (the llm is trained through text_loss only for text outputs)
            losses = {}
            if Modalities.TEXT_OUTPUT in task.value.outputs:
                assert self.text_loss is not None
                losses["text_loss"] = self.text_loss
            if Modalities.SPEECH in task.value.outputs:
                assert self.audio_loss is not None
                losses["audio_loss"] = self.audio_loss
            if Modalities.PICTO_OUTPUT in task.value.outputs:
                assert self.picto_loss is not None
                losses["picto_loss"] = self.picto_loss
            if len(losses) == 0:
                raise NotImplementedError(f" The current training {task} is not implemented")
            if weights is None:
                weights = {k: 1.0 for k in losses}
            return sum(weights[k] * v for k, v in losses.items()) / len(losses)
        else:
            raise NotImplementedError(f" The current training {training_type} is not implemented")

class PantaMultiModal(PreTrainedModel):
    """ Panta Multi Modal model, with text encoder, audio decoder and picto decoder"""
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
        
    def init_from_pretrained(self, name_text_model: str) -> None:
        """ Initialise model with weights of pre-trained model

        Args:
            name_text_model (str): Name of the llm
        """
        self.text_model.init_from_pretrained(name_text_model=name_text_model)
        self.decoder_audio.init_from_pretrained(name_text_model=name_text_model)
        self.decoder_picto.init_from_pretrained(name_text_model=name_text_model)
        self.tie_weights_hand()
    
    def get_parameter_vision_adapter(self) -> Iterator[nn.parameter.Parameter]:
        """ Return parameters of the picto input adapter (only those with requires_grad)"""
        # Latent mode: 1) Multi-modal projector 2) Pooling image. Id mode: picto id embedding
        for param in self.text_model.picto_id_embedding.parameters():
            if param.requires_grad:
                yield param
        for param in self.text_model.pooling_image.parameters():
            if param.requires_grad:
                yield param
        for param in self.text_model.multi_modal_projector.parameters():
            if param.requires_grad:
                yield param

    def get_parameter_vision_encoder(self) -> Iterator[nn.parameter.Parameter]:
        """ Return the parameters of the vision encoder"""
        for param in self.text_model.vision_tower.parameters():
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

    def _get_optimizers_schedulers(
            self,
            lr: float,
            learning_rate_adapter: float,
            learning_rate_decoder: float,
            weight_decay: float,
            name_optimizer: str,
            name_scheduler: str,
            nb_steps: int,
            training_type: Training_type,
            min_learning_rate: float,
            modality_info: ModalityInfo,
            nb_warmup_steps: int
        ) -> tuple[dict[AvailableTasks, list], dict[AvailableTasks, list]]:
        """ Re

        Args:
            lr (float): Learning rate for optimizers
            weight_decay (float): Weight decay
            name_optimizer (str): Name of the optimizer
            name_scheduler (str): Name of the scheduler
            nb_steps (int): Total number of steps
            training_type (Training_type): _description_
            min_learning_rate (float): _description_
            modality_info (ModalityInfo): _description_

        Raises:
            NotImplementedError: Name error if training_type is unknown

        Returns:
            dict[AvailableTasks]: tuple[dict[AvailableTasks, list], dict[AvailableTasks, list]]
        """
        logging.debug(f"Training type: {training_type}")
        logging.debug("Initializing optimizers and schedulers")
        logging.debug(f" All hyperparamerts, lr={lr}, weight_decay={weight_decay}, name_optimizer={name_optimizer}, name_scheduler={name_scheduler}, nb_steps={nb_steps}, training_type={training_type}, min_learning_rate={min_learning_rate}, modality_info={modality_info}, nb_warmup_steps={nb_warmup_steps}")
        if training_type == "adapter_decoder":
            optimizers_tasks = {}
            schedulers_tasks = {}

            # VISION INPUT Part
            params_vision_adapter = list(self.get_parameter_vision_adapter())
            if params_vision_adapter:
                optimizer_adapter_vision = optimizer_constructor(name_optimizer)(
                    params_vision_adapter, lr=learning_rate_adapter, weight_decay=weight_decay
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
                    params_decoder_audio, lr=learning_rate_decoder, weight_decay=weight_decay
                )
                scheduler_decoders_audio = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_audio, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.SPEECH]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2SPEECH] = [optimizers_decoders_audio]
                schedulers_tasks[AvailableTasks.TEXT2SPEECH] = [scheduler_decoders_audio]
            
            # DECODER PICTO output
            params_decoder_vision = list(self.get_parameter_decoder_vision())
            if params_decoder_vision:
                optimizers_decoders_vision = optimizer_constructor(name_optimizer)(
                    params_decoder_vision, lr=learning_rate_decoder, weight_decay=weight_decay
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

            # Vision encoder input
            params_vision_encoder = list(self.get_parameter_vision_encoder())
            if params_vision_encoder:
                optimizer_encoder_vision = optimizer_constructor(name_optimizer)(
                    params_vision_encoder, lr=learning_rate_adapter, weight_decay=weight_decay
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
                    params_decoder_audio, lr=learning_rate_decoder, weight_decay=weight_decay
                )
                scheduler_decoders_audio = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_audio, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.SPEECH]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2SPEECH] = [optimizers_decoders_audio]
                schedulers_tasks[AvailableTasks.TEXT2SPEECH] = [scheduler_decoders_audio]

            # Decoder picto output
            params_decoder_vision = list(self.get_parameter_decoder_vision())
            if params_decoder_vision:
                optimizers_decoders_vision = optimizer_constructor(name_optimizer)(
                    params_decoder_vision, lr=learning_rate_decoder, weight_decay=weight_decay, betas=(0.9, 0.95)
                )
                scheduler_decoders_vision = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_vision, 
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.PICTO_OUTPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                optimizers_tasks[AvailableTasks.TEXT2PICTO] = [optimizers_decoders_vision]
                schedulers_tasks[AvailableTasks.TEXT2PICTO] = [scheduler_decoders_vision]
        elif training_type == "full_model":
            # One optimizer/scheduler per trainable module. Each task steps only the modules it trains, so each
            # scheduler is stepped only when its module is updated -> t_initial is scaled by the ratio of these tasks.
            optimizers_tasks = {task: [] for task in AvailableTasks}
            schedulers_tasks = {task: [] for task in AvailableTasks}

            # LLM (language model + lm_head): trained by every task with a text output
            params_llm = list(self.get_parameter_llm()) + [param for param in self.text_model.lm_head.parameters() if param.requires_grad]
            if params_llm:
                optimizer_llm = optimizer_constructor(name_optimizer)(
                    params_llm, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
                )
                scheduler_llm = scheduler_constructor(name_scheduler)(
                    optimizer_llm,
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.TEXT_OUTPUT]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.TEXT_OUTPUT in task.value.outputs:
                        optimizers_tasks[task].append(optimizer_llm)
                        schedulers_tasks[task].append(scheduler_llm)

            # Decoder audio output
            params_decoder_audio = list(self.get_parameter_decoder_audio())
            if params_decoder_audio:
                optimizers_decoders_audio = optimizer_constructor(name_optimizer)(
                    params_decoder_audio, lr=learning_rate_decoder, weight_decay=weight_decay, betas=(0.9, 0.95)
                )
                scheduler_decoders_audio = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_audio,
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.SPEECH]), 1),
                    lr_min=min_learning_rate,
                    warmup_t=nb_warmup_steps
                )
                for task in AvailableTasks:
                    if Modalities.SPEECH in task.value.outputs:
                        optimizers_tasks[task].append(optimizers_decoders_audio)
                        schedulers_tasks[task].append(scheduler_decoders_audio)

            # Decoder picto output
            params_decoder_vision = list(self.get_parameter_decoder_vision())
            if params_decoder_vision:
                optimizers_decoders_vision = optimizer_constructor(name_optimizer)(
                    params_decoder_vision, lr=learning_rate_decoder, weight_decay=weight_decay
                )
                scheduler_decoders_vision = scheduler_constructor(name_scheduler)(
                    optimizers_decoders_vision,
                    t_initial=max(math.floor(nb_steps * modality_info.outputs[Modalities.PICTO_OUTPUT]), 1),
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
            name_optimizer=config["training"]["name_optimizer"],
            name_scheduler=config["training"]["name_scheduler"],
            nb_steps=config["training"]["nb_steps"],
            training_type=config["training"]["training_type"],
            min_learning_rate=config["training"]["min_learning_rate"],
            modality_info=dataset_training.modality_ratio(),
            nb_warmup_steps=config["training"]["nb_warmup_steps"],
        )
    
    def forward(
        self,
        training_type: str | None = None,
        task: AvailableTasks | None = None,
        input_ids: LongTensor | None = None,
        attention_mask: LongTensor | None = None,
        pixel_values: FloatTensor | None = None,
        image_sizes: LongTensor | None = None,
        picto_ids_input: LongTensor | None = None,
        labels: LongTensor | None = None,
        input_ids_picto: LongTensor | None = None,
        attention_mask_picto: LongTensor | None = None,
        labels_picto: LongTensor | None = None,
        labels_speech: LongTensor | None = None,
        attention_mask_audio: LongTensor | None = None,
        input_ids_speech: LongTensor | None = None,
        vision_feature_layer: None | int | list[int] = None,
        **kwargs
    ) -> Any:
        if (training_type == "encoder_decoder" or training_type == "adapter_decoder" or training_type == "full_model") and (task == AvailableTasks.TEXT2PICTO or task == AvailableTasks.TEXT2SPEECH):
            with torch.no_grad():
                text_output: Mistral3CausalLMOutputWithPast =  self.text_model(
                    training_type=training_type,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_sizes=image_sizes,
                    picto_ids_input=picto_ids_input,
                    labels=labels,
                    vision_feature_layer=vision_feature_layer,
                    **kwargs
                )
        else:
            text_output: Mistral3CausalLMOutputWithPast = self.text_model(
                training_type=training_type,
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                picto_ids_input=picto_ids_input,
                labels=labels,
                vision_feature_layer=vision_feature_layer,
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
    
    def save_model_safetensors(self, name_to_save: str, dtype: torch.dtype = torch.bfloat16) -> None:
        """ Save the model, floating point tensors are cast to dtype (bf16 by default: the fp32 master weights would
        double the size of the checkpoint). Same format as safetensors.torch.save_model: shared tensors (tied lm_head)
        are saved only once, they are re-tied at loading (load_model_safetensors is not strict). """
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
    
    def load_model_safetensors(self, name_to_load: str, prefixes: tuple[str, ...] | None = None) -> tuple[list[str], list[str]]:
        """ Load a checkpoint (not strict: the tied lm_head of the decoders are not saved). Returns (missing, unexpected) keys.
        With prefixes, only the weights starting with one of them are loaded (and missing is restricted to them) """
        path = Path(f"{name_to_load}.safetensors")
        if prefixes is None:
            return load_model(self, path, strict=False)
        with safe_open(str(path), "pt") as f:
            state_dict = {k: f.get_tensor(k) for k in f.keys() if k.startswith(prefixes)}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        # A tied weight is loaded through its partner (lm_head <-> embed_tokens of the decoders)
        tied = {**self._tied_weights_keys, **{v: k for k, v in self._tied_weights_keys.items()}}
        missing = [k for k in missing if k.startswith(prefixes) and tied.get(k) not in state_dict]
        return missing, list(unexpected)
    
    def log_nb_param_model(self):
        param_picto_encoder = sum(p.numel() for p in self.text_model.vision_tower.parameters()) / 1e6 
        param_llm = sum(p.numel() for p in self.text_model.language_model.parameters()) / 1e6
        param_audio_decoder = sum(p.numel() for p in self.decoder_audio.parameters()) / 1e6
        param_picto_decoder = sum(p.numel() for p in self.decoder_picto.parameters()) / 1e6
        all_param = param_picto_encoder + param_llm + param_audio_decoder + param_picto_decoder
        logging.info(f"Number of parameters: {all_param:.2f}M")
        logging.info(f"Number of parameters picto encoder: {param_picto_encoder:.2f}M")
        logging.info(f"Number of parameters llm: {param_llm:.2f}M")
        logging.info(f"Number of parameters audio decoder: {param_audio_decoder:.2f}M")
        logging.info(f"Number of parameters picto decoder: {param_picto_decoder:.2f}M")

    def log_nb_trainable_param_model(self):
        param_picto_encoder = sum(p.numel() for p in self.text_model.vision_tower.parameters() if p.requires_grad) / 1e6
        param_picto_adapter = sum(
            p.numel()
            for module in (self.text_model.multi_modal_projector, self.text_model.pooling_image, self.text_model.picto_id_embedding)
            for p in module.parameters() if p.requires_grad
        ) / 1e6
        param_llm = sum(p.numel() for p in self.text_model.language_model.parameters() if p.requires_grad) / 1e6
        param_llm += sum(p.numel() for p in self.text_model.lm_head.parameters() if p.requires_grad) / 1e6
        param_audio_decoder = sum(p.numel() for p in self.decoder_audio.parameters() if p.requires_grad) / 1e6
        param_picto_decoder = sum(p.numel() for p in self.decoder_picto.parameters() if p.requires_grad) / 1e6
        all_param = param_picto_encoder + param_picto_adapter + param_llm + param_audio_decoder + param_picto_decoder
        logging.info(f"Number of trainable parameters: {all_param:.2f}M")
        logging.info(f"Number of trainable parameters picto encoder: {param_picto_encoder:.2f}M")
        logging.info(f"Number of trainable parameters picto adapter (projector, pooling, id embedding): {param_picto_adapter:.2f}M")
        logging.info(f"Number of trainable parameters llm: {param_llm:.2f}M")
        logging.info(f"Number of trainable parameters audio decoder: {param_audio_decoder:.2f}M")
        logging.info(f"Number of trainable parameters picto decoder: {param_picto_decoder:.2f}M")
    
    @property
    def picto_input_mode(self) -> str:
        """ How input pictos are given to the LLM: "latent" (images) or "id" (picto id embedding) """
        return getattr(self.config, "picto_input_mode", "latent")

    def manage_grad(self, training_type: Training_type, tasks_list: list[AvailableTasks]):
        if training_type == 'adapter_decoder':
            # Text 1: lm_head is outside language_model, it must be frozen too (otherwise it gets never-zeroed
            # gradients that grow the clip_grad_norm_ total norm and shrink the adapter/decoder updates)
            self.text_model.language_model.requires_grad_(False)
            self.text_model.lm_head.requires_grad_(False)
            # Audio decoder 1
            if AvailableTasks.TEXT2SPEECH in tasks_list:
                self.decoder_audio.requires_grad_(True)
            else:
                self.decoder_audio.requires_grad_(False)
            # Picto encoder 3: the adapter of the picto input mode (latent: projector + pooling, id: picto id embedding)
            train_picto_adapter = AvailableTasks.PICTO2TEXT in tasks_list
            latent_mode = self.picto_input_mode == "latent"
            self.text_model.multi_modal_projector.requires_grad_(train_picto_adapter and latent_mode)
            self.text_model.pooling_image.requires_grad_(train_picto_adapter and latent_mode)
            self.text_model.picto_id_embedding.requires_grad_(train_picto_adapter and not latent_mode)
            self.text_model.vision_tower.requires_grad_(False)
            # Picto decoder 1
            if  AvailableTasks.TEXT2PICTO in tasks_list:
                self.decoder_picto.requires_grad_(True)
            else:
                self.decoder_picto.requires_grad_(False)

        elif training_type == 'encoder_decoder':
            # Text 1: lm_head is outside language_model, it must be frozen too (otherwise it gets never-zeroed
            # gradients that grow the clip_grad_norm_ total norm and shrink the adapter/decoder updates)
            self.text_model.language_model.requires_grad_(False)
            self.text_model.lm_head.requires_grad_(False)

            # Audio decoder 1
            if AvailableTasks.TEXT2SPEECH in tasks_list:
                self.decoder_audio.requires_grad_(True)
            else:
                self.decoder_audio.requires_grad_(False)

            # Picto encoder 2: latent mode trains the whole vision path, id mode the picto id embedding
            train_picto_adapter = AvailableTasks.PICTO2TEXT in tasks_list
            latent_mode = self.picto_input_mode == "latent"
            self.text_model.multi_modal_projector.requires_grad_(train_picto_adapter and latent_mode)
            self.text_model.pooling_image.requires_grad_(train_picto_adapter and latent_mode)
            self.text_model.vision_tower.requires_grad_(train_picto_adapter and latent_mode)
            self.text_model.picto_id_embedding.requires_grad_(train_picto_adapter and not latent_mode)

            # Picto decoder 1
            if  AvailableTasks.TEXT2PICTO in tasks_list:
                self.decoder_picto.requires_grad_(True)
            else:
                self.decoder_picto.requires_grad_(False)

        elif training_type == 'full_model':
            # Static requires_grad (FSDP): everything is trainable except the picto encoder (vision tower + adapter,
            # or picto id embedding). The llm is frozen on the fly in the forward (torch.no_grad) for TEXT2PICTO and TEXT2SPEECH.
            self.text_model.language_model.requires_grad_(True)
            self.text_model.lm_head.requires_grad_(True)
            self.text_model.multi_modal_projector.requires_grad_(False)
            self.text_model.pooling_image.requires_grad_(False)
            self.text_model.picto_id_embedding.requires_grad_(False)
            self.text_model.vision_tower.requires_grad_(False)
            self.decoder_audio.requires_grad_(True)
            self.decoder_picto.requires_grad_(True)

        else:
            raise NotImplementedError(f" The current training {training_type} is not implemented")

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
        picto_ids_input: torch.Tensor | None = None,
        output_picto: bool = True,
        output_speech: bool = True,
        global_tokens: torch.Tensor = None,
        max_length_text: int = 50,
        max_length_audio: int = 300,
        max_length_picto: int = 50,
        return_generated_text_only: bool=True,
    ):
        len_input_sequence = input_ids.size(1)
        output_dict = {}
        if generate_text:
            num_beam = 4
            text_output = self.text_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                picto_ids_input=picto_ids_input,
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
                    picto_ids_input=picto_ids_input,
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
            #labels = labels[:, :-1]
        else:
            hidden_states_text = self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                picto_ids_input=picto_ids_input,
            ).hidden_states
            sequences = input_ids
            if labels is  None:
                raise "We should use label"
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
                do_sample=True,
                # length_penalty=0.7, 
                # num_beams=3,
                # temperature=0.6,
                # top_p=0.9
                num_beams=1,                # sampling pur, pas de beam
                temperature=0.7,            # légèrement plus haut aide à sortir des boucles
                top_p=0.9,
                top_k=50,                   # ajoute un filet de sécurité
                repetition_penalty=1.15,    
            )
            output_dict["audio"] = {"audio": audio_output.sequences, "global_tokens": global_tokens}
        if return_generated_text_only:
            output_dict["text"] = output_dict["text"][:, len_input_sequence:]
        return output_dict
        


