""" Auto Regressive Decoder for other modalities as picto and speech"""
from typing import Any
import torch
from transformers import AutoModel, Cache, GenerationMixin, Ministral3Config, Mistral3Model, Mistral3PreTrainedModel
from transformers.models.mistral3.modeling_mistral3 import Mistral3CausalLMOutputWithPast
from torch import Tensor, nn
from torch import LongTensor, FloatTensor


class TextProjector(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        
        self.norm = nn.LayerNorm(dim)
        
        self.proj = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim, dim, bias=False)
        )
        
        self.alpha = nn.Parameter(torch.ones(1) * 0.1)
        
        nn.init.xavier_uniform_(self.proj[0].weight)
        nn.init.zeros_(self.proj[3].weight)  # start near identity
        
    def forward(self, x):
        return x + self.alpha * self.proj(self.norm(x))
    
    

class TextProjector(nn.Module):
    """ Projector for the text features to be injected in the decoder"""
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj: nn.Sequential = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.GELU(),
            nn.Linear(dim, dim, bias=False)
        )
        # Initialize the weights
        nn.init.xavier_uniform_(self.proj[0].weight)
        nn.init.xavier_uniform_(self.proj[2].weight)
    
    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)




class ArDecoder(Mistral3PreTrainedModel, GenerationMixin):
    def __init__(self, config: Ministral3Config, nb_start_layer: int, text_id_token: int) -> None:
        """ Constructor of auto regressive decoder

        Args:
            config (Ministral3Config): Config to build the module
            nb_start_layer (int): Number of start layer # TODO: to remove
            text_id_token (int): TODO: To remove
        """
        super().__init__(config)
        self.nb_start_layer: int = nb_start_layer
        self.text_id_token: int = text_id_token
        self.model: nn.Module = AutoModel.from_config(config)
        self.lm_head: nn.Linear = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.post_init()
        self.text_projector: TextProjector = TextProjector(config.hidden_size)

    def init_from_pretrained(self, name_text_model: str,) -> None:
        """ Initialise model with weights of pre-trained model"""
        pretrained_model = Mistral3Model.from_pretrained(name_text_model)
        for index_model, index_model_ref in enumerate(range(self.nb_start_layer, 0)):
            self.model.layers[index_model].load_state_dict(
                pretrained_model.language_model.layers[index_model_ref].state_dict()
            )
    def get_placeholder_mask_text(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, text_features: torch.FloatTensor
    ) -> torch.BoolTensor:
        """ Replace Text tokens by their hidden representation

        Args:
            input_ids (torch.LongTensor): Input ids of the current output modality
            inputs_embeds (torch.FloatTensor): Input embeddings of the current output modality
            text_features (torch.FloatTensor): Text features from the llm

        Raises:
            ValueError: Text features and text tokens do not match

        Returns:
            torch.BoolTensor: Boolean mask indicating positions of special text tokens
        """
        special_text_mask = input_ids == self.text_id_token
        n_text_tokens = special_text_mask.sum()
        special_text_mask = special_text_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        n_text_features = text_features.shape[0] * text_features.shape[1]
        if inputs_embeds[special_text_mask].numel() != text_features.numel():
            raise ValueError(
                f"Text features and text tokens do not match: tokens: {n_text_tokens}, features {n_text_features}"
            )
        return special_text_mask
    
    def forward(
        self,
        input_ids: LongTensor | None = None,
        attention_mask: LongTensor | None = None,
        hidden_states_text: FloatTensor | None = None,
        attention_mask_text: LongTensor | None = None,
        labels: LongTensor | None = None,
        output_attentions : bool | None = None,
        output_hidden_states: bool | None = None,
        past_key_values: None | Cache = None,
        use_cache: bool | None = None,
        return_dict: bool | None = None,
        inputs_embeds: None | torch.FloatTensor = None,
        cache_position: None | torch.LongTensor = None,
        **kwargs
    ) -> Any:
        # Set default values
        output_hidden_states = True # TODO change it
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        # Get the input embeddings layer
        inputs_embeds = self.get_input_embeddings()(input_ids)
        if hidden_states_text is not None:
            #hidden_states_text = hidden_states_text[self.nb_start_layer - 1] # min 1
            hidden_states_text_extracted = hidden_states_text[attention_mask_text.bool()]
            hidden_states_text_projected = self.text_projector(hidden_states_text_extracted)
            inputs_embeds = inputs_embeds.to(
                dtype=hidden_states_text_projected.dtype,
                device=hidden_states_text_projected.device
            )
            special_text_mask = self.get_placeholder_mask_text(input_ids, inputs_embeds, hidden_states_text_projected)
            inputs_embeds = inputs_embeds.masked_scatter(special_text_mask, hidden_states_text_projected)

        # Forward pass through the model
        outputs = self.model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True, # TODO: Change it
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        # Extract last hidden layers and compute logits
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs
            )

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
        hidden_states_text=None,
        attention_mask_text=None,
        attention_mask=None,
        cache_position=None,
        logits_to_keep=None,
        **kwargs,
    ):
        """
        Function called just before foward pass in inference
        """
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
            # If we're in cached decoding stage, hidden states text should be None if it is not the first step
            model_inputs["hidden_states_text"] = hidden_states_text
            model_inputs["attention_mask_text"] = attention_mask_text
        return model_inputs