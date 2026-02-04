from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Any
import torch
from transformers import AutoConfig, AutoFeatureExtractor, DacModel, MimiModel
from torch import nn

from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.model.bicodec_tokenizer import BiCodecTokenizer
from torch.nn.utils.rnn import pad_sequence

class BasePantaAudioTokenizer(DacModel, ABC):

    @abstractmethod
    def encode(self, audios: list[str]) -> Any:
        pass

    @abstractmethod
    def decode(self, audios: Any) -> Any:
        pass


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
    


class SpecialToken(IntEnum):
    TEXT = 0
    PAD = 1
    BOS_AC = 2
    EOS_AC = 3
    BOS_TEXT = 4
    EOS_TEXT = 5
    BOS_SEM = 6
    EOS_SEM = 7



class BiCodecPantaTokenizer(BasePantaAudioTokenizer):
    def __init__(self, device="cpu") -> None:
        self.tokenizer = BiCodecTokenizer(device=device)
        self.sampling_rate = self.tokenizer.config["sample_rate"]

        self.size_vq_quantizer_speaker = (
            self.tokenizer.model.speaker_encoder.quantizer.codebook_size
        )
        self.size_vq_quantizer_acoustic = (
            self.tokenizer.model.quantizer.codebook_size
        )
        self.special_token = SpecialToken
        self.init_vocab()


    def init_vocab(self):
        self.num_special_tokens = len(self.special_token)
        self.speaker_offset = self.num_special_tokens
        self.acoustic_offset = (
            self.num_special_tokens + self.size_vq_quantizer_speaker
        )

        self.size_vocabulary = (
            self.num_special_tokens
            + self.size_vq_quantizer_speaker
            + self.size_vq_quantizer_acoustic
        )

        self.min_index_to_predict = self.acoustic_offset

    def process_input(self, attention_mask_text, audio_paths: list[str]):
        batch_size = attention_mask_text.size(0)

        # ---- text lengths (remove EOS, keep BOS handled explicitly)
        size_text = attention_mask_text.sum(-1) - 1  # (B,)

        # ---- audio encoding
        global_tokens, semantic_tokens, attention_mask = self.encode(audio_paths)
        size_speech = torch.ceil(
            attention_mask.sum(-1) / attention_mask.shape[1]
            * semantic_tokens.shape[1]
        ).long()

        sequences = []

        for i in range(batch_size):
            # ===== TEXT CONDITIONING =====
            text_tokens = torch.full(
                (size_text[i],),
                self.special_token.TEXT,
                dtype=torch.long,
            )

            # ===== SPEAKER TOKENS =====
            speaker_tokens = global_tokens[i].squeeze() + self.speaker_offset

            # ===== ACOUSTIC TOKENS =====
            acoustic_tokens = (
                semantic_tokens[i, : size_speech[i]] + self.acoustic_offset
            )

            seq = torch.cat(
                [
                    torch.tensor([self.special_token.BOS_TEXT]),
                    text_tokens,
                    torch.tensor([self.special_token.EOS_TEXT]),

                    torch.tensor([self.special_token.BOS_AC]),
                    speaker_tokens,
                    torch.tensor([self.special_token.EOS_AC]),

                    torch.tensor([self.special_token.BOS_SEM]),
                    acoustic_tokens,
                    torch.tensor([self.special_token.EOS_SEM]),
                ]
            )
            sequences.append(seq)
        ### padding left
        inputs_ids = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=self.special_token.PAD,
            padding_side="left",
        )

        return inputs_ids





    
    def encode(self, audios: list[str]) -> Any:
        all_audio = []
        voice_speaker = []
        for i, audio in enumerate(audios):
            audio_process, speaker_voice = self.tokenizer.process_audio(audio)
            all_audio.append(audio_process)
            voice_speaker.append(speaker_voice)
        batch = {
            "wav": all_audio,
            "ref_wav": torch.stack(voice_speaker),
        }
        return self.tokenizer.tokenize_batch(batch)

    def decode(self, semantic_tokens, global_tokens) -> list:
        return self.tokenizer.detokenize(global_tokens=global_tokens.squeeze(), semantic_tokens=semantic_tokens)

