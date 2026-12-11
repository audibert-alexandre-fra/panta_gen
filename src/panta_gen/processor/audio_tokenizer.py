""" Audio tokenizer used to encode audio into discrete tokens and to generate audio"""
from abc import ABC, abstractmethod
from enum import IntEnum
import os
from pathlib import Path
import random
from typing import Any
import numpy as np
import torch
from transformers import AutoConfig, AutoFeatureExtractor, DacModel, DacPreTrainedModel, MimiModel, PretrainedConfig, Wav2Vec2Config
from torch import nn
from torch import Tensor

from panta_gen.data_processing.base_collate import InputModel
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.model.bicodec_tokenizer import BiCodecTokenizer
from torch.nn.utils.rnn import pad_sequence
import soundfile as sf


class BasePantaAudioTokenizer(DacModel, ABC):
    """ Abstract class for Audio token

    Args:
        DacModel (_type_): Dac Model # Warning not used just for processor class its needed
        ABC (_type_): Abstract class
    """
    @abstractmethod
    def encode(self, audios: list[str]) -> Any:
        pass

    @abstractmethod
    def decode(self, audios: Any) -> Any:
        pass

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

    @property
    @abstractmethod
    def text_id_token(self) -> int:
        pass


# Not described currently because it is not used
class MimiPantaAudioTokenizer(BasePantaAudioTokenizer):
    def __init__(self, model_name: str="kyutai/mimi", device="cpu", num_quantizers: int=16) -> None: # TODO num quantizers and docstring
        nn.Module.__init__(self)
        self._device = device
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        pretrained_config = AutoConfig.from_pretrained(model_name)
        pretrained_config.num_quantizers = num_quantizers
        self.num_quantizers = num_quantizers
        self.model: nn.Module = MimiModel.from_pretrained(model_name, config=pretrained_config)
        self.model.to(device)
        self.model.eval()
        self.sampling_rate = self.feature_extractor.sampling_rate
        self.frame_rate = pretrained_config._frame_rate
        self.padding_index = pretrained_config.codebook_size# TODO renomer
        self.end_sequence_index = self.padding_index + 1
    
    def process_audio(self, audios: list[str]) -> Any:
        audio_preprocessed = [
            audio_preprocess(audio, sample_rate_expected=self.feature_extractor.sampling_rate)
            for audio in audios
        ]
        inputs = self.feature_extractor(
            raw_audio=audio_preprocessed,
            sampling_rate=self.feature_extractor.sampling_rate,
            return_tensors="pt"
        )
        return {k: v.to(self._device) for k, v in inputs.items()}
    

    @torch.no_grad()
    def process_input(self, audios: list[str]) -> Any:
        # Process audio
        inputs = self.process_audio(audios)
        # Compute tokens
        tokens = self.model(inputs["input_values"]).audio_codes  # (B, C, T)
        tokens = tokens.permute(0, 2, 1)
        B, T, C = tokens.shape # batch, temporel, codebook

        # Compute masks position start
        masks_start = torch.ceil(
            torch.sum(inputs["padding_mask"], dim=1) * self.frame_rate / self.sampling_rate
        ).long()
        # Compute masks shape should be (B, V, T)
        token_indices = torch.arange(T, device=self._device).unsqueeze(0)
        masks = (token_indices < masks_start.unsqueeze(1)).float()
        masks = masks.repeat_interleave(C, dim=1).reshape(B, T, C)

        # Left padding (glisser)
        for i, n_tokens in enumerate(masks_start):
            start = T - n_tokens
            tokens[i, start:] = tokens[i, :n_tokens]
            tokens[i, :start] = self.padding_index
            masks[i] = 0
            masks[i, start:] = 1.0
        assert self.padding_index  not in tokens[masks == 1]
        # Add EOS token (time axis)
        eos = torch.full((B, 1, C), self.end_sequence_index, device=self._device)
        tokens = torch.cat((tokens, eos), dim=1)
        masks  = torch.cat((masks, torch.ones((B, 1, C), device=self._device)), dim=1)

        assert self.padding_index not in tokens[masks == 1]

        # Add padding quantizers To shift
        pad_tokens = torch.full((B, self.num_quantizers, C), self.padding_index, device=self._device)
        pad_masks = torch.zeros((B, self.num_quantizers, C), device=self._device)

        tokens = torch.cat((tokens, pad_tokens), dim=1)
        masks  = torch.cat((masks, pad_masks), dim=1)

        assert self.padding_index  not in tokens[masks == 1]
        # Autoregressive codebook shift
        for q in range(self.num_quantizers):
            tokens[:, :, q] = torch.roll(tokens[:, :, q], shifts=q + 1, dims=1)
            masks[:,  :, q] = torch.roll(masks[:,  :, q], shifts=q + 1, dims=1)

        return masks, tokens

        
    @torch.no_grad()
    def encode(self, audios: list[str]) -> Any:
        inputs = self.process_audio(audios)
        return self.model(inputs["input_values"])

    @torch.no_grad()
    def decode(self, tokens: Any) -> Any:
        return self.model.decode(tokens).audio_values
    


# All special tokens for our tokenizer
class SpecialToken(IntEnum):
    TEXT = 0
    PAD = 1
    BOS_AC = 2
    EOS_AC = 3
    BOS_TEXT = 4
    EOS_TEXT = 5
    BOS_SEM = 6
    EOS_SEM = 7


from transformers import PretrainedConfig


class BiCodecPantaConfig(PretrainedConfig):
    model_type = "bicodec_panta"

    def __init__(
        self,
        mel_params=None,
        encoder=None,
        decoder=None,
        quantizer=None,
        speaker_encoder=None,
        prenet=None,
        postnet=None,
        wav2vec2_config=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if wav2vec2_config is None:
            # Built from scratch (export): local wav2vec2 config. Loaded from a saved config (Hugging Face): the serialized one,
            # so that from_pretrained does not need pre_trained_weights/
            path_wav2vec2 = Path(__file__).resolve().parent.parent / "pre_trained_weights" / "bicodec" / "wav2vec2-large-xlsr-53"
            if path_wav2vec2.exists():
                wav2vec2_config = Wav2Vec2Config.from_pretrained(str(path_wav2vec2), local_files_only=True)
            else:
                # Without pre_trained_weights/: only the default config that transformers builds to diff / print a config
                wav2vec2_config = Wav2Vec2Config()
        elif isinstance(wav2vec2_config, dict):
            wav2vec2_config = Wav2Vec2Config(**wav2vec2_config)
        self.wav2vec2_config = wav2vec2_config

        self.mel_params = mel_params or {
            "sample_rate": 16000,
            "n_fft": 1024,
            "win_length": 640,
            "hop_length": 320,
            "mel_fmin": 10,
            "mel_fmax": None,
            "num_mels": 128,
        }

        self.encoder = encoder or {
            "input_channels": 1024,
            "vocos_dim": 384,
            "vocos_intermediate_dim": 2048,
            "vocos_num_layers": 12,
            "out_channels": 1024,
            "sample_ratios": [1, 1],
        }

        self.decoder = decoder or {
            "input_channel": 1024,
            "channels": 1536,
            "rates": [8, 5, 4, 2],
            "kernel_sizes": [16, 11, 8, 4],
        }

        self.quantizer = quantizer or {
            "input_dim": 1024,
            "codebook_size": 8192,
            "codebook_dim": 8,
            "commitment": 0.25,
            "codebook_loss_weight": 2.0,
            "use_l2_normlize": True,
            "threshold_ema_dead_code": 0.2,
        }

        self.speaker_encoder = speaker_encoder or {
            "input_dim": 128,
            "out_dim": 1024,
            "latent_dim": 128,
            "token_num": 32,
            "fsq_levels": [4, 4, 4, 4, 4, 4],
            "fsq_num_quantizers": 1,
        }

        self.prenet = prenet or {
            "input_channels": 1024,
            "vocos_dim": 384,
            "vocos_intermediate_dim": 2048,
            "vocos_num_layers": 12,
            "out_channels": 1024,
            "condition_dim": 1024,
            "sample_ratios": [1, 1],
            "use_tanh_at_final": False,
        }

        self.postnet = postnet or {
            "input_channels": 1024,
            "vocos_dim": 384,
            "vocos_intermediate_dim": 2048,
            "vocos_num_layers": 6,
            "out_channels": 1024,
            "use_tanh_at_final": False,
        }
        self.volume_normalize = True
        self.highpass_cutoff_freq = 40
        self.segment_duration = 2.4
        self.max_val_duration = 12
        self.latent_hop_length = 320
        self.ref_segment_duration = 6
        self.sample_rate = 16_000

class BiCodecPantaTokenizer(DacModel):
    """ Currently our main tokenizer which is a simple VQ"""
    config_class = BiCodecPantaConfig
    all_tied_weights_keys = {}
    
    def __init__(self, config: BiCodecPantaConfig | None = None, device: str="cpu", init_with_config=True) -> None:
        """ Constructor of our tokenizer

        Args:
            device (str, optional): Device for nn.Module of our tokenizer. Defaults to "cpu".
        """
        if config is None:
            config = BiCodecPantaConfig()
        DacPreTrainedModel.__init__(self, config=config)
        self._device = device # Set the device
        self.tokenizer = BiCodecTokenizer(device=device, config=self.config if init_with_config else None) # Intilize our tokenizer
        try:
            self.sampling_rate = self.tokenizer.config["sample_rate"] # Get the sampling rate
        except:
            self.sampling_rate = self.config.mel_params["sample_rate"]

        self.size_vq_quantizer_speaker = (
            self.tokenizer.model.speaker_encoder.quantizer.codebook_size
        ) # Get the size of acoustic quantizer
        self.size_vq_quantizer_acoustic = (
            self.tokenizer.model.quantizer.codebook_size
        ) # Get the size of semantic quantizer
        self.special_token = SpecialToken # Set all special tokens
        self.init_vocab() # Intialize our vocabulary
        self.name_or_path = "panta_tokenizer"


    def init_vocab(self) -> None:
        """ Initilize our vocabulary we have to notice that we not save a dictionnary but only offset factors
        """
        self.num_special_tokens = len(self.special_token) # Length of special tokens
        self.speaker_offset = self.num_special_tokens # Offset of special tokens
        self.semantic_offset = (
            self.num_special_tokens + self.size_vq_quantizer_speaker
        ) # semantic_offset

        self.size_vocabulary = (
            self.num_special_tokens
            + self.size_vq_quantizer_speaker
            + self.size_vq_quantizer_acoustic
        )

        self.min_index_to_predict = self.semantic_offset # We note predict accoustic and special tokens

    def process_input(self, nb_text_token: Tensor, audio_paths: list[str], global_tokens_conditioning: Tensor | None = None) -> dict[InputModel, Tensor]:
        """ Method used to process the input

        Args:
            nb_text_token (Tensor): Important to know the number of real text token to add
            audio_paths (list[str]): paths to the audios
            global_tokens_conditioning (Tensor | None): Global tokens for conditioning

        Returns:
            dict[str, Tensor]: Dictionnary containing good inputs for the model
        """
        size_text = nb_text_token # Text the number of real text token for each sample in the batch
        global_tokens, semantic_tokens, attention_mask = self.encode(audio_paths) # Encode the audios
        sequences = []
        # Build all sequence for the batch
        for i in range(len(nb_text_token)):
            text_tokens = torch.full(
                (size_text[i],),
                self.special_token.TEXT,
                dtype=torch.long,
            ) # Conditionning with text tokens
            if global_tokens_conditioning is None:
                speaker_tokens = global_tokens[i].squeeze() + self.speaker_offset # Conditionning with the speaker tokens
            else:
                speaker_tokens = global_tokens_conditioning.squeeze() + self.speaker_offset # Conditionning with the speaker tokens
            semantic_tokens_current = semantic_tokens[i] + self.semantic_offset # Semantic tokens with offset
            # Build template
            seq = torch.cat(
                [
                    torch.tensor([self.special_token.BOS_TEXT]),
                    text_tokens,
                    torch.tensor([self.special_token.EOS_TEXT]),

                    torch.tensor([self.special_token.BOS_AC]),
                    speaker_tokens.detach().cpu(),
                    torch.tensor([self.special_token.EOS_AC]),

                    torch.tensor([self.special_token.BOS_SEM]),
                    semantic_tokens_current.detach().cpu(),
                    torch.tensor([self.special_token.EOS_SEM]),
                ]
            )
            sequences.append(seq)
        ### Padding left
        inputs_ids = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=self.special_token.PAD,
            padding_side="left",
        )
        return inputs_ids

    def preprocess_audio_infer(self, nb_text_token: Tensor, global_tokens: Tensor | None) -> Tensor:
        size_text = nb_text_token
        sequences = []
        # Build all sequence for the batch
        for i in range(len(nb_text_token)):
            text_tokens = torch.full(
                (size_text[i],),
                self.special_token.TEXT,
                dtype=torch.long,
            ) # Conditionning with text tokens
            if global_tokens is not None:
                speaker_tokens = global_tokens[i].squeeze() # Conditionning with the speaker tokens 
            # Build template
                seq = torch.cat(
                    [
                        torch.tensor([self.special_token.BOS_TEXT]),
                        text_tokens,
                        torch.tensor([self.special_token.EOS_TEXT]),

                        torch.tensor([self.special_token.BOS_AC]),
                        speaker_tokens.detach().cpu(),
                        torch.tensor([self.special_token.EOS_AC]),

                        torch.tensor([self.special_token.BOS_SEM]),
                    ]
                )
            else:
                seq = torch.cat(
                    [
                        torch.tensor([self.special_token.BOS_TEXT]),
                        text_tokens,
                        torch.tensor([self.special_token.EOS_TEXT]),
                        torch.tensor([self.special_token.BOS_SEM]),
                    ]
                )
            sequences.append(seq)
        ### Padding left
        inputs_ids = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=self.special_token.PAD,
            padding_side="left",
        )
        return inputs_ids

    def encode(self, audios: list[str]) -> tuple[Tensor, Tensor, Tensor]:
        """ Method to encode a list into tokens / no shifting is done here

        Args:
            audios (list[str]): list of path

        Returns:
            Any: 
        """
        all_audio = [] 
        voice_speaker = []
        for i, audio in enumerate(audios):
            audio_process, speaker_voice = self.tokenizer.process_audio(audio) # Preprocess the audio for good sampling rate
            all_audio.append(audio_process) # Add the audio in the batch
            voice_speaker.append(speaker_voice) # Add the speaker voice
        batch = {
            "wav": all_audio,
            "ref_wav": torch.stack(voice_speaker),
        } # Good format for the model
        return self.tokenizer.tokenize_batch(batch) # Tokenize the batch

    def encode_with_padding(self, audio_paths: list[str]) -> tuple[Tensor, Tensor, Tensor]:
        """ Return Global tokens, and semantic tokens, with padding and shiftting. Use for inference

        Args:
            audio_paths (list[str]): all path

        Returns:
            tuple[Tensor, Tensor, Tensor]: global tokens, semantic tokens
        """
        global_tokens, semantic_tokens, attention_mask = self.encode(audio_paths)
        semantic_tokens = [single_seg + self.semantic_offset for single_seg in semantic_tokens] # Add the offse
        global_tokens = [single_global + self.speaker_offset for single_global in global_tokens]
        return global_tokens, semantic_tokens

    def decode_with_padding(self, global_tokens: Tensor, semantic_tokens: Tensor) -> np.ndarray:
        """ Method to decode signal with tokens"""
        all_output = []
        for global_token, semantic_token in zip(global_tokens, semantic_tokens):
            semantic_token = semantic_token[semantic_token >= self.semantic_offset]
            semantic_token = semantic_token - self.semantic_offset
            global_token = global_token - self.speaker_offset
            output = self.tokenizer.detokenize(global_tokens=global_token.unsqueeze(0), semantic_tokens=semantic_token.unsqueeze(0))
            all_output.append(output)
        return all_output

    def save_audio(self, audio_array: np.ndarray, path_to_save: str):
        sf.write(path_to_save, audio_array, samplerate=self.sampling_rate)

    def decode(self, semantic_tokens: Tensor, acoustic_tokens: Tensor) -> np.ndarray:
        """ Method to decode signal with tokens

        Args:
            semantic_tokens (Tensor): Semantic tokens
            acoustic_tokens (Tensor): Acoustic tokens

        Returns:
            list: _description_
        """
        return self.tokenizer.detokenize(
            global_tokens=acoustic_tokens,
            semantic_tokens=semantic_tokens
        )
    
    @property
    def vocab_size(self) -> int:
        """ Return the size of the vocabulary

        Returns:
            int: _description_
        """
        return self.size_vocabulary
    
    @property
    def text_id_token(self) -> int:
        """ Return the id of the special token for text

        Returns:
            int: _description_
        """
        return self.special_token.TEXT

    @property
    def pad_token_id(self) -> int:
        """ Return the id of the special token for audio

        Returns:
            int: _description_
        """
        return self.special_token.PAD

    @property
    def eos_token_id(self) -> int:
        """ Return the id of the special token for audio

        Returns:
            int: _description_
        """
        return self.special_token.EOS_SEM
    
    @property
    def nb_speaker_encoding_tokens(self):
        return 34 # 32 for the speaker and 2 for the BOS and EOS

    def remove_ac_section(self, seq: Tensor) -> Tensor:
        """ Remove the acoustic section from the sequence"""
        start = (seq == self.special_token.BOS_AC).nonzero(as_tuple=True)[0].item()
        end = (seq == self.special_token.EOS_AC).nonzero(as_tuple=True)[0].item()
        return torch.cat((seq[:start], seq[end+1:]))

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        return {k: v for k, v in sd.items() if "mel_transformer" not in k}

    def load_state_dict(self, state_dict, *args, **kwargs):
        # strict=False car mel_transformer n'est jamais dans le state_dict sauvegardé
        return super().load_state_dict(state_dict, strict=False, *args, **kwargs)

    def to_dict(self):
        output = super().to_dict()
        output.pop("audio_tokenizer", None)
        return output