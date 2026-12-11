""" All collate functions for inference of our model"""
import math
from torch import Tensor
from typing import Any

from panta_gen.data_processing.base_collate import InputModel
from typing_extensions import override

from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_PICTO_QUESTION, PROMPT_ANSWER_SPEECH_QUESTION, PROMPT_ANSWER_TEXT_QUESTION, SYSTEM_PROMPT, PROMPT_INSTRUCT_COPY, PROMPT_INSTRUCT_COPY_PICTO, PROMPT_INSTRUCT_COPY_SPEECH, PROMPT_INSTRUCT_PICTO2TEXT, PROMPT_INSTRUCT_SPEECH2TEXT, PROMPT_REMOVE_MARKDOWN
from panta_gen.data_processing.utils import audio_preprocess
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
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
        if batch[0].get("speech_path_output", None) is not None:
            ground_truth["speech"] = [single_input["speech_path_output"] for single_input in batch]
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
        batch_enc = self.processor(
            text=[
                "[IMG]"* len(single_input["pictos_path"])*self.processor.nb_tokens_per_picto
                for single_input in batch
            ],
            images=[single_input["pictos_path"] for single_input in batch], # images_inputs,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        ground_truth = {}
        if batch[0].get("speech_path_output", None) is not None:
            ground_truth["speech"] = [single_input["speech_path_output"] for single_input in batch]
        if batch[0].get("pictos_path", None) is not None:
            ground_truth["pictos_path"] = [single_input["pictos_path"] for single_input in batch]
        if batch[0].get("text", None) is not None:
            ground_truth["text"] = [single_input["text"] for single_input in batch]
        batch_enc["generate_text"] = True
        return batch_enc, ground_truth


class SpeechToAllInfer:
    def __init__(self, processor: PantaProcessor):
        super().__init__()
        self.processor = processor

    @override
    def __call__(self, batch: list[dict[str, Any]]) -> dict[InputModel, Tensor]:
        """ Take speech as input and merge the speech to the text as input for the model

        Args:
            batch (list[dict[str, Any]]): Batch of samples
            processor (PantaProcessor): PantaProcessor to deal with all modalities

        Returns:
            dict[InputModel, Tensor]: Containing mask for speech encoder, text, features for the speech and labels for the text.
        """
        # Catch the sampling rate for the audio
        sampling_rate = self.processor.feature_extractor.sampling_rate
        # Preprocess the audio to obtain the desire sampling rate for our model
        audio = [
            audio_preprocess(audio_path=single_input["speech_path_input"], sample_rate_expected=sampling_rate) if not isinstance(single_input["speech_path_input"], list) else
            audio_preprocess(audio_path=single_input["speech_path_input"][1], tar_path=single_input["speech_path_input"][0], sample_rate_expected=sampling_rate)
            for single_input in batch
        ]
        # Preprocess the feature for the audio. Normaly don't need to specified the sampling rate it is alread good.
        audio_process = self.processor.feature_extractor(audio, return_attention_mask=True, return_tensors="pt", sampling_rate=16000)
        # In Mistral Model we need to add special token. Remove it if not needed
        # We add special token to have in text decoding [AUDIO][TEXT][TEXT][TEXT]
        batch_enc = self.processor(
            text=[ "[AUDIO]" * math.floor(attention_mask_audio.sum().item() / self.processor.compress_audio_ration)
                  for single_input, attention_mask_audio in zip(batch, audio_process['attention_mask'])],
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        audio_process["attention_mask_audio_encoder"] = audio_process.pop("attention_mask")
        batch_enc['attention_mask_audio_encoder'] = audio_process["attention_mask_audio_encoder"]
        batch_enc['input_features'] = audio_process['input_features']
        ground_truth = {}
        if batch[0].get("speech_path_output", None) is not None:
            ground_truth["speech"] = [single_input["speech_path_output"] for single_input in batch]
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_PICTO + single_input["text_input"]},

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
        if batch[0].get("speech_path_output", None) is not None:
            ground_truth["speech"] = [single_input["speech_path_output"] for single_input in batch]
        if batch[0].get("pictos_path_output", None) is not None:
            ground_truth["pictos_path_output"] = [single_input["pictos_path_output"] for single_input in batch]
        if batch[0].get("text_input", None) is not None:
            ground_truth["text_input"] = [single_input["text_input"] for single_input in batch]
        batch_enc["generate_text"] = False
        return batch_enc, ground_truth




def _ground_truth(batch: list[dict[str, Any]]) -> dict[str, list]:
    """ Ground truth of a batch: every input/output key (text_*, pictos_path_*, speech_path_*) present in the samples """
    return {
        key: [single_input[key] for single_input in batch]
        for key in ("text_input", "text_output", "pictos_path_input", "pictos_path_output", "speech_path_input", "speech_path_output")
        if batch[0].get(key, None) is not None
    }


class FixedVoiceInferCollate:
    """ Base of the inference collates *InferTranscribe / *InferInstruct.

    Builds the user turn of the training collates (same prompt, same system prompt), without the assistant answer when the
    text is generated, and adds the speaker (BiCodec global) tokens to the batch, so that
    model.generate(**batch_enc, output_speech=True) always gets its global_tokens.

    The voice is fixed and cannot be changed: SPEAKER_TOKENS (raw BiCodec codes), shifted by speaker_offset as in
    process_input at training.
    """
    def __init__(self, processor: PantaProcessor) -> None:
        """ Constructor

        Args:
            processor (PantaProcessor): Processor
        """
        super().__init__()
        self.processor: PantaProcessor = processor
        self.global_tokens: Tensor = SPEAKER_TOKENS.reshape(-1).cpu().long() + processor.audio_tokenizer.speaker_offset

    def add_global_tokens(self, batch_enc: dict, batch_size: int) -> None:
        """ Adds global_tokens, (batch_size, nb_global_tokens): the same voice for every sample """
        batch_enc["global_tokens"] = self.global_tokens.unsqueeze(0).repeat(batch_size, 1)

    def finalize(self, batch_enc: dict, batch: list[dict[str, Any]], generate_text: bool) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Adds generate_text and the voice, returns the batch and its ground truth """
        batch_enc["generate_text"] = generate_text
        self.add_global_tokens(batch_enc, len(batch))
        return batch_enc, _ground_truth(batch)

    def encode_pictos_question(self, batch: list[dict[str, Any]], prompt: str, system_prompt: str | None) -> dict:
        """ User turn: prompt then the pictos of pictos_path_input (as PictoToText* / PictoToTextPictoSpeech* collates) """
        return self.processor(
            text=[
                self.processor.apply_chat_template(
                    inputs=[
                        {"role": "user",
                         "content": [
                             {"type": "text", "text": prompt},
                             {"type": "pictos", "pictos_path": single_input["pictos_path_input"]}
                         ]},
                    ], system_prompt=system_prompt
                )[0]
                for single_input in batch
            ],
            images=[single_input["pictos_path_input"] for single_input in batch],
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
            padding=True
        )

    def encode_speech_question(self, batch: list[dict[str, Any]], prompt: str, system_prompt: str | None) -> dict:
        """ User turn: prompt then the audio of speech_path_input (as SpeechToText* / SpeechToTextPictoSpeech* collates) """
        all_text = []
        all_audio_features = []
        for single_input in batch:
            text, audio_feature = self.processor.apply_chat_template(
                inputs=[
                    {"role": "user",
                     "content": [
                         {"type": "text", "text": prompt},
                         {"type": "audio", "speech_path": single_input["speech_path_input"]}
                     ]},
                ], system_prompt=system_prompt
            )
            all_text.append(text)
            all_audio_features.append(audio_feature)
        batch_enc = self.processor(
            text=all_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
            padding=True
        )
        batch_enc["input_features"] = torch.cat([audio_feature[0]["input_features"] for audio_feature in all_audio_features], dim=0)
        batch_enc["attention_mask_audio_encoder"] = torch.cat([audio_feature[0]["attention_mask"] for audio_feature in all_audio_features], dim=0)
        return batch_enc

    def encode_text_question(self, batch: list[dict[str, Any]], prompt: str, system_prompt: str | None) -> dict:
        """ User turn: prompt + text_input (as TextToTextPictoSpeech* collate) """
        return self.processor(
            text=[
                self.processor.apply_chat_template(
                    inputs=[
                        {"role": "user",
                         "content": [{"type": "text", "text": prompt + single_input["text_input"]}]},
                    ], system_prompt=system_prompt
                )[0]
                for single_input in batch
            ],
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
            padding=True
        )


##### Transcription: the content is transcribed / copied, no system prompt (auxiliary tasks) #####

class PictoToAllInferTranscribe(FixedVoiceInferCollate):
    """ Picto transcription (picto2text): same prompt as PictoToTextInstructCollate, the text is generated.

    Voice: fixed, SPEAKER_TOKENS (see FixedVoiceInferCollate).
    Sample keys: pictos_path_input, and optionally text_output / pictos_path_output / speech_path_output as ground truth.
    """
    def __call__(self, batch: list[dict[str, Any]]) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Returns the model inputs and the ground truth """
        batch_enc = self.encode_pictos_question(batch, prompt=PROMPT_INSTRUCT_PICTO2TEXT, system_prompt=None)
        return self.finalize(batch_enc, batch, generate_text=True)


class SpeechToAllInferTranscribe(FixedVoiceInferCollate):
    """ Speech transcription (speech2text): same prompt as SpeechToTextInstructCollate, the text is generated.

    Voice: fixed, SPEAKER_TOKENS (see FixedVoiceInferCollate).
    Sample keys: speech_path_input, and optionally text_output / pictos_path_output / speech_path_output as ground truth.
    """
    def __call__(self, batch: list[dict[str, Any]]) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Returns the model inputs (with the Whisper features and their mask) and the ground truth """
        batch_enc = self.encode_speech_question(batch, prompt=PROMPT_INSTRUCT_SPEECH2TEXT, system_prompt=None)
        return self.finalize(batch_enc, batch, generate_text=True)


class Text2AllInferTranscribe(FixedVoiceInferCollate):
    """ Text transcription into pictos and/or speech: the assistant copies the text (no text generation) and the decoder
    heads produce the outputs, in one pass (model.generate with output_picto / output_speech).

    The default prompt (PROMPT_INSTRUCT_COPY) does not name the output modality, unlike the training prompts of the copy
    tasks (PROMPT_INSTRUCT_COPY_PICTO in TextToPictoInstructCollate, PROMPT_INSTRUCT_COPY_SPEECH in
    TextToSpeechInstructCollate): pass one of them as `prompt` to match the training condition of that output.

    Voice: fixed, SPEAKER_TOKENS (see FixedVoiceInferCollate).
    Sample keys: text_input, and optionally text_output / pictos_path_output / speech_path_output as ground truth.
    """
    def __init__(self, processor: PantaProcessor, prompt: str = PROMPT_INSTRUCT_COPY) -> None:
        """ Constructor

        Args:
            processor (PantaProcessor): Processor
            prompt (str): Copy prompt put before the text in the user turn
        """
        super().__init__(processor)
        self.prompt: str = prompt

    def __call__(self, batch: list[dict[str, Any]]) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Returns the model inputs (labels mask the user turn) and the ground truth """
        batch_enc = self.processor(
            text=[
                self.processor.apply_chat_template(
                    inputs=[
                        {"role": "user",
                         "content": [{"type": "text", "text": self.prompt + single_input["text_input"]}]},
                        {"role": "assistant",
                         "content": [{"type": "text", "text": single_input["text_input"]}]},
                    ]
                )[0]
                for single_input in batch
            ],
            max_length=self.processor.model_max_length,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        # Labels: only the assistant answer (after the last [/INST]), as in training
        labels = torch.clone(batch_enc["input_ids"])
        inst_end_token_id = self.processor.tokenizer(["[/INST]"])["input_ids"][0][1]
        for i, ids in enumerate(labels):
            inst_end_pos = (ids == inst_end_token_id).nonzero()[-1].item()
            labels[i, :inst_end_pos + 1] = -100
        batch_enc["labels"] = labels
        return self.finalize(batch_enc, batch, generate_text=False)


##### Instruct: the model answers the question (combo tasks), SYSTEM_PROMPT, the answer is generated #####

class TextToAllInferInstruct(FixedVoiceInferCollate):
    """ Text question -> text answer, then pictos / speech of the answer (text2textpictospeech): same prompt as
    TextToTextPictoSpeechInstructCollate (SYSTEM_PROMPT + PROMPT_ANSWER_TEXT_QUESTION), without the assistant answer.

    Voice: fixed, SPEAKER_TOKENS (see FixedVoiceInferCollate).
    Sample keys: text_input, and optionally text_output / pictos_path_output / speech_path_output as ground truth.
    """
    def __call__(self, batch: list[dict[str, Any]]) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Returns the model inputs and the ground truth """
        batch_enc = self.encode_text_question(batch, prompt=PROMPT_ANSWER_TEXT_QUESTION, system_prompt=SYSTEM_PROMPT)
        return self.finalize(batch_enc, batch, generate_text=True)


class PictoToAllInferInstruct(FixedVoiceInferCollate):
    """ Picto question -> text answer, then pictos / speech of the answer (picto2textpictospeech): same prompt as
    PictoToTextPictoSpeechInstructCollate (SYSTEM_PROMPT + PROMPT_ANSWER_PICTO_QUESTION + pictos), without the assistant answer.

    Voice: fixed, SPEAKER_TOKENS (see FixedVoiceInferCollate).
    Sample keys: pictos_path_input, and optionally text_output / pictos_path_output / speech_path_output as ground truth.
    """
    def __call__(self, batch: list[dict[str, Any]]) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Returns the model inputs and the ground truth """
        batch_enc = self.encode_pictos_question(batch, prompt=PROMPT_ANSWER_PICTO_QUESTION, system_prompt=SYSTEM_PROMPT)
        return self.finalize(batch_enc, batch, generate_text=True)


class SpeechToAllInferInstruct(FixedVoiceInferCollate):
    """ Speech question -> text answer, then pictos / speech of the answer (speech2textpictospeech): same prompt as
    SpeechToTextPictoSpeechInstructCollate (SYSTEM_PROMPT + PROMPT_ANSWER_SPEECH_QUESTION + audio), without the assistant answer.

    Voice: fixed, SPEAKER_TOKENS (see FixedVoiceInferCollate).
    Sample keys: speech_path_input, and optionally text_output / pictos_path_output / speech_path_output as ground truth.
    """
    def __call__(self, batch: list[dict[str, Any]]) -> tuple[dict[InputModel, Tensor], dict[str, list]]:
        """ Returns the model inputs (with the Whisper features and their mask) and the ground truth """
        batch_enc = self.encode_speech_question(batch, prompt=PROMPT_ANSWER_SPEECH_QUESTION, system_prompt=SYSTEM_PROMPT)
        return self.finalize(batch_enc, batch, generate_text=True)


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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_SPEECH + phrase},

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
        if batch[0].get("speech_path_output", None) is not None:
            ground_truth["speech"] = [single_input["speech_path_output"] for single_input in batch]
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_SPEECH + single_input},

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
            images=[single_input["pictos_path"] for single_input in batch], # images_inputs,
            return_tensors="pt",
            truncation=True,
            max_length=self.processor.model_max_length,
            padding=True
        )
        ground_truth = {}
        if batch[0].get("speech_path_output", None) is not None:
            ground_truth["speech"] = [single_input["speech_path_output"] for single_input in batch]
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
                                 {"type": "text", "text": PROMPT_INSTRUCT_COPY_SPEECH + single_input["text"]},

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
