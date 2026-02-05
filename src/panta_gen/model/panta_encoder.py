import torch
from typing_extensions import override
from transformers import  AutoModel, AutoModelForSpeechSeq2Seq, GenerationMixin, MistralConfig, AutoConfig
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector, Mistral3ForConditionalGeneration, Mistral3Model, Mistral3CausalLMOutputWithPast
from torch import Tensor, nn
from torch import LongTensor, FloatTensor
from typing import Any


class AttentionPoolSimple(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # Linear pour scorer chaque token
        self.attn = nn.Linear(hidden_dim, 1, bias=False)  # bias inutile ici

    def forward(self, x):  # x: (B, num_tokens, D)
        scores = self.attn(x)          # (B, num_tokens, 1)
        weights = torch.softmax(scores, dim=1)  # softmax sur les tokens
        pooled = (weights * x).sum(dim=1)       # weighted sum sur dim tokens
        return pooled


class WhisperTimeDownsamplerGLU(nn.Module):
    """ Downsample by a factor 2

    Args:
        nn (_type_): _description_
    """
    def __init__(self, input_dim, output_dim, stride=2):
        super().__init__()

        self.conv = nn.Conv1d(
            input_dim,
            output_dim * 2,
            kernel_size=stride,
            stride=stride
        )

        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: Tensor):
        x = x.transpose(1, 2)
        x = self.conv(x)
        x, gate = x.chunk(2, dim=1)
        x = x * torch.sigmoid(gate)
        x = x.transpose(1, 2)
        return self.norm(x)



class PantaTextGenerator(Mistral3Model):

    def __init__(self, config):
        
        nn.Module.__init__(self)
        super().__init__(config=config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        # Explicite tied
        self.lm_head.weight = self.language_model.embed_tokens.weight
        self.pooling_image =  AttentionPoolSimple(config.text_config.hidden_size)
        self.post_init()
        self.audio_encoder = AutoModelForSpeechSeq2Seq.from_config(config.audio_config).model.encoder
        self.audio_adapter = WhisperTimeDownsamplerGLU(
            input_dim=config.audio_config.hidden_size,
            output_dim=config.text_config.hidden_size,
            stride=2
        )
    
    def init_from_pretrained(self, name_text_model: str, name_audio_model: str):
        """
        Initialise les poids depuis un modèle pré-entraîné
        
        Args:
            name_text_model: nom du modèle sur HuggingFace ou chemin local
            **kwargs: arguments pour from_pretrained (device_map, torch_dtype, etc.)
        """
        pretrained_model = Mistral3Model.from_pretrained(name_text_model)
        self.load_state_dict(pretrained_model.state_dict(), strict=False)
        pre_trained_audio_model = AutoModelForSpeechSeq2Seq.from_pretrained(name_audio_model).model.encoder
        self.audio_encoder.load_state_dict(pre_trained_audio_model.state_dict(), strict=False)
        assert self.lm_head.weight is self.language_model.embed_tokens.weight
    
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: None | int | list[int] = None,
        **kwargs,
    ):
        """
        Obtains image last hidden states from the vision tower and apply multimodal projection.

        Args:
            pixel_values (`torch.FloatTensor]` of shape `(batch_size, channels, height, width)`):
               The tensors corresponding to the input images.
            vision_feature_layer (`Union[int, list[int]]`, *optional*):
                The index of the layer to select the vision feature. If multiple indices are provided,
                the vision feature of the corresponding indices will be concatenated to form the
                vision features.
            image_sizes (`torch.Tensor`, *optional*):
                Tensor containing the image sizes as returned by the processor.
        Returns:
            image_features (`torch.Tensor`): Image feature tensor of shape `(num_images, image_length, embed_dim)`).
        """
        vision_feature_layer = (
            vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
        )
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        # this is not memory efficient at all (output_hidden_states=True) will save all the hidden states.
        image_outputs = self.vision_tower(pixel_values, image_sizes=image_sizes, output_hidden_states=True, **kwargs)
        if isinstance(vision_feature_layer, int):
            selected_image_feature = image_outputs.hidden_states[vision_feature_layer]
        else:
            hs_pool = [image_outputs.hidden_states[layer_idx] for layer_idx in vision_feature_layer]
            selected_image_feature = torch.cat(hs_pool, dim=-1)
        image_features = self.multi_modal_projector(selected_image_feature.squeeze(0), image_sizes)
        downsample_ratio = self.vision_tower.patch_size * self.config.spatial_merge_size
        split_sizes = [(height // downsample_ratio) * (width // downsample_ratio) for height, width in image_sizes]
        image_features = torch.split(image_features.squeeze(0), split_sizes)
        return image_features


    def get_placeholder_mask_vision(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, image_features: torch.FloatTensor
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        n_image_features = image_features.shape[0] * image_features.shape[1]
        if inputs_embeds[special_image_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
            )
        return special_image_mask

    def get_placeholder_mask_audio(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, audio_features: torch.FloatTensor
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_audio_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_audio_mask = special_audio_mask.all(-1)
        else:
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
        **kwargs
    ) -> Any:
        output_hidden_states = True
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        
        inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                image_sizes=image_sizes,
            )
            image_features = torch.stack(image_features).to(inputs_embeds.device, inputs_embeds.dtype)
            image_features = self.pooling_image(image_features)
            special_image_mask = self.get_placeholder_mask_vision(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
        
        if input_features is not None:
            audio_features = self.audio_encoder(input_features, attention_mask=attention_mask_audio_encoder).last_hidden_state # Batch x 1500 x 1280
            audio_features = self.audio_adapter(audio_features) #Batch x 750 x 1280
            # padding right:
            nb_tokens = torch.floor(attention_mask_audio_encoder.sum(dim=1) / 4).long() # TODO: hardcoded 4
            token_audio_to_keep = torch.arange((audio_features.shape[1]), dtype=torch.long, device=audio_features.device)
            token_audio_to_keep = token_audio_to_keep.reshape(1, -1) < nb_tokens.reshape(-1, 1)
            audio_features_extracted = audio_features[token_audio_to_keep]
            #audio_features_extracted = audio_features_extracted.reshape(inputs_embeds.shape[0], -1)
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
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions
        )
        
        

    # ) -> Union[tuple, Mistral3CausalLMOutputWithPast]:
    #     r"""
    #     ```"""
    #     output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    #     output_hidden_states = (
    #         output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    #     )
    #     return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    #     outputs = self.model(
    #         input_ids=input_ids,
    #         pixel_values=pixel_values,
    #         attention_mask=attention_mask,
    #         position_ids=position_ids,
    #         past_key_values=past_key_values,
    #         inputs_embeds=inputs_embeds,
    #         use_cache=use_cache,
    #         output_attentions=output_attentions,
    #         output_hidden_states=output_hidden_states,
    #         return_dict=True,
    #         cache_position=cache_position,
    #         image_sizes=image_sizes,
    #         **kwargs,
    #     )

    #     hidden_states = outputs[0]
    #     # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
    #     slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    #     logits = self.lm_head(hidden_states[:, slice_indices, :])

    #     loss = None
    #     if labels is not None:
    #         loss = self.loss_function(
    #             logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
    #         )

        # return Mistral3CausalLMOutputWithPast(
        #     loss=loss,
        #     logits=logits,
        #     past_key_values=outputs.past_key_values,
        #     hidden_states=outputs.hidden_states,
        #     attentions=outputs.attentions,
        #     image_hidden_states=outputs.image_hidden_states,
        # )