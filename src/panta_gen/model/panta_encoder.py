""" Define Panta LLM and all encoders componnents"""
import logging
import torch
from typing_extensions import override
from transformers import  AutoConfig, AutoModel, AutoModelForSpeechSeq2Seq, Cache, FineGrainedFP8Config, GenerationMixin, Ministral3Config, Mistral3ForConditionalGeneration, Mistral3PreTrainedModel, PixtralVisionModel
from transformers.models.mistral3.modeling_mistral3 import  Mistral3Model, Mistral3CausalLMOutputWithPast, Mistral3MultiModalProjector
from transformers import initialization as init
from torch import Tensor, nn
import torch.nn.functional as F
from torch import LongTensor, FloatTensor
from typing import Any
from typing import Optional


class PerceiverPooling(nn.Module):
    """ One perceiver layer: nb_tokens_per_picto learned latents cross-attend to the image tokens of each picto,
    then a residual MLP """
    def __init__(self, hidden_dim: int, nb_tokens_per_picto: int, num_heads: int = 32, mlp_ratio: int = 2) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden = hidden_dim
        self.num_heads = num_heads
        self.latents = nn.Parameter(torch.empty(nb_tokens_per_picto, hidden_dim))
        self.norm_latents = nn.LayerNorm(hidden_dim)
        self.norm_inputs = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # Values are taken from the raw (not normalized) image tokens to stay in the projector output space
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm_mlp = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_ratio * hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(mlp_ratio * hidden_dim, hidden_dim, bias=False),
        )

    def reset_parameters(self, std: float) -> None:
        """ Gentle init: identity values/output and zero MLP output, so at init the pooling is a
        softmax-weighted mean of the image tokens, in the space the LLM already knows """
        init.normal_(self.latents, mean=0.0, std=std)
        for norm in (self.norm_latents, self.norm_inputs, self.norm_mlp):
            init.ones_(norm.weight)
            init.zeros_(norm.bias)
        init.normal_(self.q_proj.weight, mean=0.0, std=std)
        init.normal_(self.k_proj.weight, mean=0.0, std=std)
        init.eye_(self.v_proj.weight)
        init.eye_(self.o_proj.weight)
        init.normal_(self.mlp[0].weight, mean=0.0, std=std)
        init.zeros_(self.mlp[2].weight)

    def forward(self, x: Tensor) -> Tensor:  # Shape: (B, num_tokens, D) -> (B * nb_tokens_per_picto, D)
        B, N, D = x.shape
        L = self.latents.shape[0]
        head_dim = D // self.num_heads
        latents = self.latents.unsqueeze(0).expand(B, -1, -1).to(x.dtype)
        q = self.q_proj(self.norm_latents(latents)).view(B, L, self.num_heads, head_dim).transpose(1, 2)
        k = self.k_proj(self.norm_inputs(x)).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        # The latents are only queries: the output is the attended content
        h = self.o_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D))
        h = h + self.mlp(self.norm_mlp(h))
        return h.reshape(-1, self.hidden)


class WhisperTimeDownsamplerGLU(nn.Module):
    """ Downsample by a factor 2, adapter of whisper model

    Args:
        nn (_type_): _description_
    """
    def __init__(self, input_dim: int, output_dim: int, stride: int=2) -> None:
        """ Simple GLU layer to downsample the audio features from whisper

        Args:
            input_dim (int): Dimension of the input features
            output_dim (int): Dimension of the otput features
            stride (int, optional): To descrease the dimensions. Defaults to 2.
        """
        super().__init__()

        self.conv = nn.Conv1d(
            input_dim,
            output_dim * 2,
            kernel_size=stride,
            stride=stride
        )

        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        x = self.conv(x)
        x, gate = x.chunk(2, dim=1)
        x = x * torch.sigmoid(gate)
        x = x.transpose(1, 2)
        return self.norm(x)


def position_ids_in_meshgrid(height, width, max_width, device):
    h = torch.arange(height, device=device)
    w = torch.arange(width, device=device)
    h_grid, w_grid = torch.meshgrid(h, w, indexing="ij")

    ids = h_grid * max_width + w_grid
    ids = ids.reshape(-1)  # [tokens]

    return ids



class PixtralImageEncoder(PixtralVisionModel):
    """ Pixtral image encoder"""
    def __init__(self, config):
        super().__init__(config)
    
    def forward(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor,
        output_hidden_states: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        *args,
        **kwargs):

        # pass images through initial convolution independently
        patch_embeds = self.patch_conv(pixel_values)
        B, C, H_patch, W_patch = patch_embeds.shape
        seq_len = H_patch * W_patch
        patch_embeds = patch_embeds.permute(0, 2, 3, 1).reshape(B, seq_len, C)
        patch_embeds = self.ln_pre(patch_embeds)

        # positional embeddings
        position_ids = position_ids_in_meshgrid(height=H_patch, width=W_patch, max_width=self.config.image_size // self.config.patch_size, device=patch_embeds.device)
        kwargs["position_ids"] = position_ids

        position_embeddings = self.patch_positional_embedding(patch_embeds, position_ids)

        return self.transformer(
            patch_embeds,
            attention_mask=None,
            position_embeddings=position_embeddings,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            return_dict=True,
            **kwargs,
        )



# Speech encoder used when a checkpoint was saved without audio_config (checkpoints built while the speech input was removed)
DEFAULT_AUDIO_MODEL = "openai/whisper-large-v3"


class PantaTextGenerator(Mistral3Model, GenerationMixin):
    """ Panta Text Generation"""
    def __init__(self, config: Ministral3Config) -> None:
        """ Initialize the model"""
        Mistral3PreTrainedModel.__init__(self, config=config)
        self.vision_tower = PixtralImageEncoder(config.vision_config)
        self.multi_modal_projector = Mistral3MultiModalProjector(config)
        # dtype: follow the requested dtype (fp32 by default, dtype of from_pretrained) and not the one of the text config (bf16)
        self.language_model = AutoModel.from_config(config.text_config, dtype=torch.get_default_dtype())

        self.lm_head: nn.Linear = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False
        )
        # Explicite tied
        #self.lm_head.weight = self.language_model.embed_tokens.weight
        # Pooling layer for image features: nb_tokens_per_picto latents per picto
        self.pooling_image: PerceiverPooling = PerceiverPooling(
            hidden_dim=config.text_config.hidden_size,
            nb_tokens_per_picto=config.nb_tokens_per_picto
        )
        self.nb_tokens_per_picto = config.nb_tokens_per_picto
        # Post init to initialize weights of new modules
        self.post_init()
        # Initilise the audio encoder and its associated adapter
        if getattr(config, "audio_config", None) is None:
            logging.warning(f"No audio_config in the model config, the speech encoder is built from {DEFAULT_AUDIO_MODEL}")
            config.audio_config = AutoConfig.from_pretrained(DEFAULT_AUDIO_MODEL)
        # dtype: follow the requested dtype (fp32 by default, torch_dtype of from_pretrained) and not the one of the whisper config (fp16)
        self.audio_encoder: nn.Module = AutoModelForSpeechSeq2Seq.from_config(config.audio_config, dtype=torch.get_default_dtype()).model.encoder # Keep only the encoder part
        self.audio_adapter: nn.Module = WhisperTimeDownsamplerGLU(
            input_dim=config.audio_config.hidden_size,
            output_dim=config.text_config.hidden_size,
            stride=2
        )
    
    @override
    def _init_weights(self, module: nn.Module) -> None:
        """ Default init, then the gentle init of the perceiver (applied after its children: see smart_apply).
        Checkpoints saved before the perceiver have no pooling weights: the perceiver is initialized here """
        super()._init_weights(module)
        if isinstance(module, PerceiverPooling):
            module.reset_parameters(std=getattr(self.config.text_config, "initializer_range", 0.02))
    
    def init_from_pretrained(self, name_text_model: str, name_audio_model: str) -> None:
        """ Initialise the model with the correct pre-trained weights """
        if "Instruct" not in name_text_model:
            pretrained_model = Mistral3Model.from_pretrained(name_text_model)
            self.load_state_dict(pretrained_model.state_dict(), strict=False)
        else:
            pretrained_model = Mistral3ForConditionalGeneration.from_pretrained(
                name_text_model,
                device_map="auto",
                quantization_config=FineGrainedFP8Config(dequantize=True)
            )
            state_dict = pretrained_model.state_dict()
            new_state_dict = {}
            nb = len('model.')
            for k, v in state_dict.items():
                if k.startswith('model.'):
                    new_state_dict[k[nb:]] = v
                else:
                    new_state_dict[k] = v
            self.load_state_dict(new_state_dict, strict=False)
        self.init_audio_encoder_from_pretrained(name_audio_model=name_audio_model)
        #assert self.lm_head.weight is self.language_model.embed_tokens.weight # Check tied weights
        del pretrained_model

    def init_audio_encoder_from_pretrained(self, name_audio_model: str) -> None:
        """ Initialise the speech encoder with the pre-trained weights (the adapter is not pre-trained) """
        pre_trained_audio_model = AutoModelForSpeechSeq2Seq.from_pretrained(name_audio_model).model.encoder # Keep only the encoder part
        self.audio_encoder.load_state_dict(pre_trained_audio_model.state_dict(), strict=False)
        del pre_trained_audio_model
    
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: None | int | list[int] = None,
        training_type: str | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor]:
        """ Extract the image features from the vision tower"""
        vision_feature_layer = (
            vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
        )
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        # this is not memory efficient at all (output_hidden_states=True) will save all the hidden states.
        if training_type == 'adapter_decoder' or training_type == 'full_model' or training_type == 'full_model_multitask' or training_type == 'full_model_multitask_detached': # frozen picto encoder
            with torch.no_grad():
                image_outputs = self.vision_tower(pixel_values, image_sizes=image_sizes, output_hidden_states=True, **kwargs)
        else:
            image_outputs = self.vision_tower(pixel_values, image_sizes=image_sizes, output_hidden_states=True, **kwargs)
        if isinstance(vision_feature_layer, int):
            selected_image_feature = image_outputs.hidden_states[vision_feature_layer]
        else:
            hs_pool = [image_outputs.hidden_states[layer_idx] for layer_idx in vision_feature_layer]
            selected_image_feature = torch.cat(hs_pool, dim=-1)
        image_features = self.multi_modal_projector(selected_image_feature.reshape(-1, selected_image_feature.shape[-1]), image_sizes)
        return image_features.reshape(selected_image_feature.shape[0], -1, self.config.text_config.hidden_size)

    def get_placeholder_mask_vision(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, image_features: torch.FloatTensor
    ) -> torch.BoolTensor:
        """ Method to get the mask position of the image tokens, to replace them

        Args:
            input_ids (torch.LongTensor): Input ids of the text model, with image tokens
            inputs_embeds (torch.FloatTensor): Embeddings of the text input
            image_features (torch.FloatTensor): Features extracted from the vision encoder

        Raises:
            ValueError: Number of image tokens do not match the number of image features

        Returns:
            torch.BoolTensor: Place holder mask
        """
        special_image_mask = input_ids == self.config.image_token_index
        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if inputs_embeds[special_image_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {image_features.shape}"
            )
        return special_image_mask

    def get_placeholder_mask_audio(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, audio_features: torch.FloatTensor
    ) -> torch.BoolTensor:
        """ Method to get the mask position of the audio tokens, to replace them

        Args:
            input_ids (torch.LongTensor): Input ids of the text model, with image tokens
            inputs_embeds (torch.FloatTensor): Embeddings of the text input
            image_features (torch.FloatTensor): Features extracted from the audio encoder
        Raises:
            ValueError: Number of audio tokens do not match the number of audio features

        Returns:
            torch.BoolTensor: Place holder mask
        """
        special_audio_mask = input_ids == self.config.audio_token_id
        n_audio_tokens = special_audio_mask.sum()
        special_audio_mask = special_audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        n_audio_features = audio_features.shape[0] * audio_features.shape[1]
        if inputs_embeds[special_audio_mask].numel() != audio_features.numel():
            raise ValueError(
                f"Audio features and audio tokens do not match: tokens: {n_audio_tokens}, features {n_audio_features}"
            )
        return special_audio_mask


    def forward(
        self,
        input_ids: LongTensor | None = None,
        attention_mask: LongTensor | None = None,
        pixel_values: FloatTensor | None = None,
        image_sizes: LongTensor | None = None,
        labels: LongTensor | None = None,
        vision_feature_layer: None | int | list[int] = None,
        output_attentions : bool | None = None,
        output_hidden_states: bool | None = None,
        input_features: FloatTensor | None = None,
        attention_mask_audio_encoder: LongTensor | None = None,
        training_type: str | None = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> Any:
        logging.debug(f"input_ids: {input_ids.shape}")
        output_hidden_states = True
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        # Get the input embeddings
        if inputs_embeds is None: # we should do that to avoid error in generate()
            inputs_embeds = self.get_input_embeddings()(input_ids)
        # Replace the image token embeddings by the image features
        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                image_sizes=image_sizes,
                training_type=training_type
            )
            image_features = self.pooling_image(image_features)
            # Compute the special mask for image tokens
            special_image_mask = self.get_placeholder_mask_vision(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            # Replace the image token embeddings by the image features
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features.to(inputs_embeds.dtype))

        # Replace the audio token embeddings by the audio features
        if input_features is not None:
            if training_type == "adapter_decoder" or training_type == "full_model" or training_type == "full_model_multitask" or training_type == "full_model_multitask_detached": # frozen speech encoder
                with torch.no_grad():
                    audio_features = self.audio_encoder(input_features, attention_mask=attention_mask_audio_encoder).last_hidden_state
            else:
                audio_features = self.audio_encoder(input_features, attention_mask=attention_mask_audio_encoder).last_hidden_state  # Batch x 1500 x 1280
            audio_features = self.audio_adapter(audio_features)  # Batch x 750 x 1280
            nb_tokens = torch.floor(attention_mask_audio_encoder.sum(dim=1) / 4).long()  # TODO: hardcoded 4
            token_audio_to_keep = torch.arange((audio_features.shape[1]), dtype=torch.long, device=audio_features.device)
            token_audio_to_keep = token_audio_to_keep.reshape(1, -1) < nb_tokens.reshape(-1, 1)
            audio_features_extracted = audio_features[token_audio_to_keep]
            audio_features_extracted = audio_features_extracted.to(dtype=inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask_audio(
                input_ids, inputs_embeds=inputs_embeds, audio_features=audio_features_extracted
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, audio_features_extracted)

        outputs = self.language_model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        # Extract the hidden states and compute the logits
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        # Compute the loss if labels are provided
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )
        # Return the outputs
        return Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions
        )
        
    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        input_features=None,
        attention_mask=None,
        cache_position=None,
        logits_to_keep=None,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

        if cache_position[0] == 0:
            # If we're in cached decoding stage, pixel values should be None because input ids do not contain special image token anymore
            # Otherwise we need pixel values to be passed to model
            model_inputs["pixel_values"] = pixel_values
            model_inputs["input_features"] = input_features
        return model_inputs

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor = None,
        **model_kwargs,
    ):
        nb_element_per_batch_picto_token = ((input_ids == self.config.image_token_index).sum(dim=1) / self.nb_tokens_per_picto).long()
        nb_element_per_batch_audio_token = (input_ids == self.config.audio_token_id).sum(dim=1)
        pixel_values = model_kwargs.pop("pixel_values", None)
        #input_features = model_kwargs.pop("input_features", None)
        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids,
            **model_kwargs,
        )
        if pixel_values is not None:
            chunks = torch.split(pixel_values, nb_element_per_batch_picto_token.tolist(), dim=0)
            pixel_values = torch.cat(
                [chunk for chunk in chunks for _ in range(expand_size)], dim=0
            )
            model_kwargs["pixel_values"] = pixel_values
        # if input_features is not None:
        #     chunks = torch.split(input_features, nb_element_per_batch_audio_token.tolist(), dim=0)
        #     input_features = torch.cat(
        #         [chunk for chunk in chunks for _ in range(expand_size)], dim=0
        #     )
        #     model_kwargs["input_features"] = input_features
        return input_ids, model_kwargs