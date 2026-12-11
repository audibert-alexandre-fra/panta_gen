""" Utils of the audio GRPO (training_grpo_ddp_audio.py): only decoder_audio is optimized, with two rewards computed on the
generated speech: the WER of an external ASR (Whisper large-v3) against the text the decoder must say, and the MOS predicted
by UTMOSv2 (voice quality, run in its own venv by utmos_worker.py).

The voice is fixed: decoder_audio is always conditioned on SPEAKER_TOKENS (panta_gen.evaluation.speaker_tokens), as in the
inference collates, and the same speaker tokens are used to decode the semantic tokens with BiCodec. The speaker tokens of the
pre-tokenized batches (input_ids_speech) are not used.

Pre-tokenized batch of a task with a speech output (text2speech, text2textpictospeech, ...):
    input_ids / attention_mask: prompt + text answer (left padding)
    labels: -100 on the prompt, then the answer tokens -> positions whose hidden states condition decoder_audio, and the
        text the generated speech must say (reference of the WER)

Input of decoder_audio for the generation (BiCodecPantaTokenizer.preprocess_audio_infer, as PantaMultiModal.generate):
    [PAD]... [BOS_TEXT] [TEXT] x n [EOS_TEXT] [BOS_AC] speaker x 32 [EOS_AC] [BOS_SEM]
then the policy generates semantic tokens and [EOS_SEM].

The generic GRPO pieces (groups of sequences, log-probabilities, normalization of the scores, sampled text answers) come
from utils_grpo.py: PictoGroups / completion_logprobs do not depend on the modality.
"""
import os
import pickle
import re
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor

from panta_gen.data_processing.base_dataset import AvailableTasks, Modalities
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.model.ar_decoder import ArDecoder
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils_grpo import (
    LLM_INPUT_KEYS,
    PictoGroups,
    completion_mask_from_eos,
    reference_texts_from_batch,
    sample_text_answers,
    use_sampled_text_answer,
)

# The groups of generated sequences do not depend on the modality (same fields for the audio decoder)
DecoderGroups = PictoGroups

# BiCodec semantic tokens: 50 tokens per second of speech
SEMANTIC_TOKENS_PER_SECOND = 50


### Model: remove the modules the audio GRPO does not use (GPU memory) ###

def prune_model_for_audio_grpo(model: PantaMultiModal, tasks: list[AvailableTasks]) -> list[str]:
    """ Remove the modules that are never used by the audio GRPO, before moving the model to the GPU. Only decoder_audio is
    trained and saved (save_decoder_audio), so nothing is lost:
        - decoder_picto: never used
        - vision tower / projector / picto pooling (picto input): if no task of the mix has a picto input
        - Whisper encoder / audio_adapter (speech input): if no task of the mix has a speech input

    Args:
        model (PantaMultiModal): Model loaded on the CPU
        tasks (list[AvailableTasks]): Tasks of the training mix (the evaluation uses the same tasks)

    Returns:
        list[str]: names of the removed modules
    """
    removed = ["decoder_picto"]
    model.decoder_picto = None
    has_picto_input = any(Modalities.PICTO_INPUT in task.value.inputs for task in tasks)
    has_speech_input = any(Modalities.SPEECH_INPUT in task.value.inputs for task in tasks)
    if not has_picto_input:
        for name in ("vision_tower", "multi_modal_projector", "pooling_image"):
            setattr(model.text_model, name, None)
            removed.append(f"text_model.{name}")
    if not has_speech_input:
        for name in ("audio_encoder", "audio_adapter"):
            setattr(model.text_model, name, None)
            removed.append(f"text_model.{name}")
    return removed


def cast_parameters_keep_buffers(module: torch.nn.Module, dtype: torch.dtype) -> None:
    """ Cast the floating parameters of a frozen module to dtype (memory), but keep its floating buffers in their dtype:
    module.to(dtype) would also cast e.g. the inv_freq of the rotary embeddings to bf16 (wrong positions on long sequences) """
    buffers = {name: buffer.clone() for name, buffer in module.named_buffers() if buffer.is_floating_point()}
    module.to(dtype=dtype)
    for name, buffer in buffers.items():
        owner_name, _, buffer_name = name.rpartition(".")
        owner = module.get_submodule(owner_name) if owner_name else module
        owner._buffers[buffer_name] = buffer.to(device=owner._buffers[buffer_name].device)


@torch.no_grad()
def encode_text_for_audio(model: PantaMultiModal, batch: dict, training_type: str, bfloat16: bool) -> tuple[Tensor, Tensor]:
    """ Frozen LLM forward on the prompt + answer, same extraction as PantaMultiModal.forward: hidden states of the layer
    nb_start_layer_audio_decoder at the answer positions (labels != -100). The hidden states are returned in fp32 (the
    frozen LLM may be stored in bf16, the decoder is fp32 with bf16 autocast, as in SFT).

    Returns:
        tuple[Tensor, Tensor]: hidden states of the answer tokens flattened in row order (N, D) and the number of answer
        tokens of each sample (B,)
    """
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
        text_output = model.text_model(
            training_type=training_type,
            **{key: batch[key] for key in LLM_INPUT_KEYS if key in batch}
        )
    position_text = batch["labels"] != -100
    hidden = text_output.hidden_states[model.config.nb_start_layer_audio_decoder - 1][position_text]
    return hidden.detach().float(), position_text.sum(dim=1)


### Generation of the speech tokens ###

def fixed_speaker_tokens(processor: PantaProcessor, device: torch.device) -> Tensor:
    """ SPEAKER_TOKENS (raw BiCodec codes) shifted by speaker_offset, as in the inference collates: (32,) """
    return (SPEAKER_TOKENS.reshape(-1).long() + processor.audio_tokenizer.speaker_offset).to(device)


def audio_suppressed_tokens(processor: PantaProcessor, vocab_size: int) -> list[int]:
    """ Tokens forbidden at the generation of the policy (and masked in its log-probabilities): everything except the
    semantic tokens and [EOS_SEM] (special tokens, speaker tokens, and the unused ids above the BiCodec vocabulary).
    The decoder never has to predict them after [BOS_SEM] (labels_speech = -100 on them in SFT). """
    audio_tokenizer = processor.audio_tokenizer
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    allowed[audio_tokenizer.semantic_offset:audio_tokenizer.size_vocabulary] = True
    allowed[audio_tokenizer.special_token.EOS_SEM] = True
    return torch.nonzero(~allowed).squeeze(1).tolist()


def build_audio_prompt(processor: PantaProcessor, nb_text_tokens: Tensor, speaker_tokens: Tensor) -> tuple[Tensor, Tensor]:
    """ Input of decoder_audio for the generation, same as PantaMultiModal.generate (left padding):
    [PAD]... [BOS_TEXT] [TEXT] x n [EOS_TEXT] [BOS_AC] speaker x 32 [EOS_AC] [BOS_SEM]

    Returns:
        tuple[Tensor, Tensor]: input_ids (B, P) and attention_mask (B, P), on the device of nb_text_tokens
    """
    device = nb_text_tokens.device
    input_ids = processor.audio_tokenizer.preprocess_audio_infer(
        nb_text_token=nb_text_tokens.cpu(),
        global_tokens=speaker_tokens.cpu().unsqueeze(0).expand(len(nb_text_tokens), -1),
    ).to(device=device).long()
    attention_mask = (input_ids != processor.audio_tokenizer.special_token.PAD).long()
    return input_ids, attention_mask


@torch.no_grad()
def _generate_audio(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        speaker_tokens: Tensor,
        num_return_sequences: int,
        max_new_tokens: int,
        bfloat16: bool,
        suppressed_tokens: list[int] | None,
        **generation_kwargs,
    ) -> DecoderGroups:
    """ Generation of num_return_sequences speech token sequences per prompt with decoder (generation_kwargs: sampling or
    greedy parameters of generate), returned as DecoderGroups (group_size = num_return_sequences) """
    prompt_ids, prompt_mask = build_audio_prompt(processor, nb_text_tokens, speaker_tokens)
    prompt_length = prompt_ids.shape[1]
    if suppressed_tokens:
        generation_kwargs["suppress_tokens"] = suppressed_tokens
    was_training = decoder.training
    decoder.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bfloat16):
        sequences = decoder.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            hidden_states_text=hidden,
            use_cache=True,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            eos_token_id=processor.eos_token_id_audio,
            pad_token_id=processor.pad_token_id_audio,
            **generation_kwargs
        )
    decoder.train(was_training)
    sequences = sequences.sequences if hasattr(sequences, "sequences") else sequences
    completion = sequences[:, prompt_length:]
    completion_mask, finished = completion_mask_from_eos(completion, processor.eos_token_id_audio)
    attention_mask = torch.cat((prompt_mask.repeat_interleave(num_return_sequences, dim=0), completion_mask), dim=1)
    hidden_chunks = torch.split(hidden, nb_text_tokens.tolist(), dim=0)
    return DecoderGroups(
        group_size=num_return_sequences,
        prompt_length=prompt_length,
        sequences=sequences,
        attention_mask=attention_mask,
        completion=completion,
        completion_mask=completion_mask,
        finished=finished,
        hidden_rows=[chunk for chunk in hidden_chunks for _ in range(num_return_sequences)],
        suppressed_tokens=suppressed_tokens or [],
    )


def generate_audio_groups(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        speaker_tokens: Tensor,
        group_size: int,
        temperature: float,
        max_new_tokens: int,
        bfloat16: bool,
        suppressed_tokens: list[int],
    ) -> DecoderGroups:
    """ Sample group_size speech sequences per prompt with the policy (pure temperature sampling: top_k=0, top_p=1, no
    repetition penalty, so the sampling distribution is softmax(logits / temperature) over the allowed tokens, the one of
    completion_logprobs). suppressed_tokens: audio_suppressed_tokens, also masked in completion_logprobs. """
    return _generate_audio(
        decoder=decoder,
        processor=processor,
        hidden=hidden,
        nb_text_tokens=nb_text_tokens,
        speaker_tokens=speaker_tokens,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        bfloat16=bfloat16,
        suppressed_tokens=suppressed_tokens,
        do_sample=True,
        num_beams=1,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
    )


def generate_audio_greedy(
        decoder: ArDecoder,
        processor: PantaProcessor,
        hidden: Tensor,
        nb_text_tokens: Tensor,
        speaker_tokens: Tensor,
        max_new_tokens: int,
        bfloat16: bool,
        repetition_penalty: float = 1.15,
    ) -> DecoderGroups:
    """ Deterministic generation for the evaluation, same as PantaMultiModal.generate (application): greedy decoding with
    repetition_penalty, no forbidden token (the non semantic tokens are dropped at the decoding, as decode_with_padding). """
    return _generate_audio(
        decoder=decoder,
        processor=processor,
        hidden=hidden,
        nb_text_tokens=nb_text_tokens,
        speaker_tokens=speaker_tokens,
        num_return_sequences=1,
        max_new_tokens=max_new_tokens,
        bfloat16=bfloat16,
        suppressed_tokens=None,
        do_sample=False,
        num_beams=1,
        repetition_penalty=repetition_penalty,
    )


### Decoding of the speech tokens into waveforms (BiCodec, frozen) ###

@torch.no_grad()
def decode_waveforms(
        audio_tokenizer: BiCodecPantaTokenizer,
        groups: DecoderGroups,
        rows: slice = slice(None),
        min_semantic_tokens: int = 10,
    ) -> list[np.ndarray | None]:
    """ BiCodec decoding of the generated semantic tokens of rows (the EOS and every non semantic token removed) with the
    fixed voice SPEAKER_TOKENS. A sequence with fewer than min_semantic_tokens semantic tokens (EOS sampled almost
    immediately) is not decoded: None (it gets the worst scores).

    Args:
        audio_tokenizer (BiCodecPantaTokenizer): BiCodec on the GPU (a separate instance from the CPU one of the processor,
            which is shared with the dataloader workers)

    Returns:
        list[np.ndarray | None]: 16 kHz float32 waveform of each row of rows
    """
    bicodec = audio_tokenizer.tokenizer
    device = next(bicodec.model.parameters()).device
    global_tokens = SPEAKER_TOKENS.reshape(1, -1).long().to(device)
    absolute_rows = list(range(groups.sequences.shape[0]))[rows]
    waveforms = []
    for row in absolute_rows:
        tokens = groups.completion[row][groups.completion_mask[row].bool()]
        tokens = tokens[tokens >= audio_tokenizer.semantic_offset]
        tokens = tokens[tokens < audio_tokenizer.size_vocabulary] - audio_tokenizer.semantic_offset
        if len(tokens) < min_semantic_tokens:
            waveforms.append(None)
            continue
        waveform = bicodec.detokenize(global_tokens=global_tokens, semantic_tokens=tokens.unsqueeze(0).to(device))[0]
        waveforms.append(np.asarray(waveform, dtype=np.float32).reshape(-1))
    return waveforms


def nb_semantic_tokens(processor: PantaProcessor, groups: DecoderGroups, rows: slice = slice(None)) -> Tensor:
    """ Number of generated semantic tokens of each row (the EOS is not counted): duration x 50 """
    completion = groups.completion[rows]
    is_semantic = groups.completion_mask[rows].bool() & (completion >= processor.audio_tokenizer.semantic_offset)
    return is_semantic.sum(dim=1)


### Score 1: WER of an external ASR (Whisper large-v3) ###

def normalize_text(text: str) -> str:
    """ Normalization of the WER (same as panta_gen.evaluation.metrics.normalize_text, not imported: that module downloads
    nltk data at import): lowercase, no accents, no punctuation, single spaces """
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """ WER of one pair after normalize_text (an empty reference: 0 if the hypothesis is also empty, 1 otherwise) """
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return float(jiwer.wer(reference, hypothesis))


class WhisperAsr:
    """ Frozen Whisper large-v3 (bf16) used as the judge of the intelligibility of the generated speech: an external ASR,
    so that the decoder cannot exploit the quirks of the speech encoder of our own model.
    Loaded from the local HF cache (offline), French transcription, greedy decoding. """

    def __init__(self, model_name: str, device: torch.device, language: str = "fr", max_new_tokens: int = 160) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.processor = WhisperProcessor.from_pretrained(model_name, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name, local_files_only=True, dtype=torch.bfloat16)
        self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.language = language
        self.max_new_tokens = max_new_tokens
        self.sampling_rate = self.processor.feature_extractor.sampling_rate

    @torch.no_grad()
    def transcribe(self, waveforms: list[np.ndarray], batch_size: int = 16) -> list[str]:
        """ Transcription of 16 kHz waveforms (< 30 s, Whisper window) """
        transcriptions = []
        for start in range(0, len(waveforms), batch_size):
            chunk = waveforms[start:start + batch_size]
            features = self.processor.feature_extractor(chunk, sampling_rate=self.sampling_rate, return_tensors="pt")
            input_features = features["input_features"].to(self.device, dtype=torch.bfloat16)
            generated = self.model.generate(
                input_features,
                language=self.language,
                task="transcribe",
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
            )
            transcriptions.extend(text.strip() for text in self.processor.batch_decode(generated, skip_special_tokens=True))
        return transcriptions


def score_wer(
        asr: WhisperAsr,
        waveforms: list[np.ndarray | None],
        references: list[str],
        max_wer: float = 1.0,
    ) -> tuple[Tensor, list[str]]:
    """ Score 1: minus the WER of the ASR transcription against the text the speech must say (higher is better), clipped
    at max_wer (insertions / hallucinations of the ASR on a broken audio can give WER >> 1, they would crush the in-group
    normalization). A sequence without audio (None) gets the worst score -max_wer.

    Args:
        asr (WhisperAsr): ASR judge
        waveforms (list[np.ndarray | None]): Output of decode_waveforms
        references (list[str]): Text of each waveform (same length)
        max_wer (float, optional): Clipping of the WER. Defaults to 1.0.

    Returns:
        tuple[Tensor, list[str]]: (nb waveforms,) scores on the device of the ASR, and the transcriptions ("" without audio)
    """
    indices = [index for index, waveform in enumerate(waveforms) if waveform is not None]
    transcriptions = [""] * len(waveforms)
    for index, text in zip(indices, asr.transcribe([waveforms[index] for index in indices])):
        transcriptions[index] = text
    wers = [
        min(word_error_rate(reference, transcription), max_wer) if waveform is not None else max_wer
        for waveform, reference, transcription in zip(waveforms, references, transcriptions)
    ]
    return -torch.tensor(wers, dtype=torch.float32, device=asr.device), transcriptions


### Score 2: MOS of UTMOSv2 (voice quality), in its own venv ###

def _write_message(stream, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _read_message(stream):
    header = stream.read(8)
    if len(header) < 8:
        raise EOFError("UTMOSv2 worker closed its output")
    (size,) = struct.unpack("<Q", header)
    payload = stream.read(size)
    if len(payload) < size:
        raise EOFError("UTMOSv2 worker closed its output")
    return pickle.loads(payload)


class UtmosScorer:
    """ Client of utmos_worker.py: UTMOSv2 runs in a subprocess with the python of its own venv (it is not installed in the
    venv of panta_gen), on the same GPU. Messages: length-prefixed pickles on stdin / stdout (the logs of the worker go to
    stderr, i.e. the .err of the job).

    config (config["training"]["grpo"]["utmos"]): python (venv of UTMOSv2), root (folder of the install: hf_home/,
    utmosv2_cache/, see dataset_instruct_judged/grpo/setup_utmos_venv.sh), num_repetitions, seed, batch_size,
    remove_silent_section, speaker (optional: {reference: ecapa_fixed_voice.pt, snapshot: local ECAPA snapshot, default
    the one of root/hf_home}): the worker also computes the speaker similarity to the fixed voice.
    """

    def __init__(self, config: dict, device: torch.device) -> None:
        root = Path(config["root"])
        env = {
            **os.environ,
            "HF_HOME": str(root / "hf_home"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "UTMOSV2_CHACHE": str(root / "utmosv2_cache"), # sic, name of the variable in utmosv2
            "PYTHONNOUSERSITE": "1",
            # Few CPU threads: the worker only preprocesses a few waveforms per call (the model runs on the GPU), and every
            # rank of the node starts one (libgomp / OpenBLAS fail when the thread limit of the node is reached)
            "OMP_NUM_THREADS": str(config.get("num_threads", 4)),
            "OPENBLAS_NUM_THREADS": str(config.get("num_threads", 4)),
            "MKL_NUM_THREADS": str(config.get("num_threads", 4)),
        }
        command = [
            config["python"], str(Path(__file__).resolve().parent / "utmos_worker.py"),
            "--device", str(device),
            "--num_repetitions", str(config.get("num_repetitions", 3)),
            "--seed", str(config.get("seed", 0)),
            "--batch_size", str(config.get("batch_size", 16)),
        ]
        if config.get("remove_silent_section", False):
            command.append("--remove_silent_section")
        self.has_speaker = config.get("speaker") is not None
        if self.has_speaker:
            snapshot = config["speaker"].get("snapshot")
            if snapshot is None:
                snapshot = next((root / "hf_home/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots").iterdir())
            command += ["--speaker_reference", str(config["speaker"]["reference"]), "--speaker_snapshot", str(snapshot)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, env=env)
        # The worker answers "ready" once the model is loaded (or dies with its traceback in stderr)
        ready = self._receive()
        assert ready == "ready", f"Unexpected message of the UTMOSv2 worker: {ready!r}"
        self.device = device

    def _receive(self):
        try:
            return _read_message(self.process.stdout)
        except EOFError as error:
            code = self.process.poll()
            raise RuntimeError(f"UTMOSv2 worker died (exit code {code}), see its traceback in the stderr of the job") from error

    def predict(self, waveforms: list[np.ndarray]) -> dict[str, np.ndarray | None]:
        """ {"mos": MOS (about 1 to 5), "speaker": cosine to the fixed voice (-1 to 1) or None without speaker config} of
        16 kHz waveforms """
        if not waveforms:
            empty = np.zeros(0, dtype=np.float32)
            return {"mos": empty, "speaker": empty if self.has_speaker else None}
        _write_message(self.process.stdin, [np.asarray(waveform, dtype=np.float32) for waveform in waveforms])
        result = self._receive()
        if "error" in result:
            raise RuntimeError(f"UTMOSv2 worker error: {result['error']}")
        return {name: None if value is None else np.asarray(value, dtype=np.float32) for name, value in result.items()}

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                _write_message(self.process.stdin, None)
                self.process.wait(timeout=60)
            except Exception:
                self.process.kill()


def score_utmos(
        utmos: UtmosScorer,
        waveforms: list[np.ndarray | None],
        min_mos: float = 1.0,
        min_speaker: float = -1.0,
    ) -> tuple[Tensor, Tensor | None]:
    """ Score 2: MOS predicted by UTMOSv2 (higher is better). A sequence without audio (None) gets min_mos (bottom of the
    MOS scale). Deterministic for a given waveform (same random crops, see utmos_worker.py): the differences inside a group
    come from the audios, not from the noise of the predictor.
    Score 3 (if the scorer has a speaker config): raw cosine between the ECAPA embedding and the fixed voice (higher is
    better), min_speaker without audio. Computed by the same worker call.

    Returns:
        tuple[Tensor, Tensor | None]: (nb waveforms,) MOS and speaker scores (None without speaker config) on the device of
        the scorer
    """
    indices = [index for index, waveform in enumerate(waveforms) if waveform is not None]
    mos = np.full(len(waveforms), min_mos, dtype=np.float32)
    speaker = np.full(len(waveforms), min_speaker, dtype=np.float32) if utmos.has_speaker else None
    if indices:
        result = utmos.predict([waveforms[index] for index in indices])
        mos[indices] = result["mos"]
        if speaker is not None:
            speaker[indices] = result["speaker"]
    return torch.from_numpy(mos).to(utmos.device), None if speaker is None else torch.from_numpy(speaker).to(utmos.device)


### Evaluation ###

@torch.no_grad()
def evaluate_grpo_audio(
        model: PantaMultiModal,
        processor: PantaProcessor,
        dataloader,
        device: torch.device,
        training_type: str,
        audio_tokenizer: BiCodecPantaTokenizer,
        asr: WhisperAsr,
        utmos: UtmosScorer,
        speaker_tokens: Tensor,
        max_new_tokens: int,
        bfloat16: bool,
        rank: int,
        world_size: int,
        add_suffix: str = "eval",
        sample_text_answer: dict | None = None,
        max_wer: float = 1.0,
        repetition_penalty: float = 1.15,
        save_audio_dir: Path | None = None,
        nb_audio_to_save: int = 0,
    ) -> tuple[dict[str, float], list[dict]]:
    """ Evaluation of the audio decoder: one speech sequence per prompt, generated as in the application (greedy, repetition
    penalty), and the mean of the raw scores over the dataset: WER (not clipped and clipped at max_wer), MOS, duration,
    fraction of truncated / empty sequences. Combo tasks with sample_text_answer: the text answer is first generated by
    the frozen LLM (beam search, eval_num_beams), as in PantaMultiModal.generate.

    The dataloader (built with world_size=1) gives the same batches on every rank: batch i is evaluated on rank
    i % world_size, the sums are then all-reduced. Collective: every rank must call it.

    save_audio_dir / nb_audio_to_save: the first nb_audio_to_save audios evaluated by each rank are saved as wav (to listen
    to the evolution of the voice from one evaluation to the next).

    Returns:
        tuple[dict[str, float], list[dict]]: metrics {add_suffix}_*, and examples of this rank (reference, transcription,
        WER, MOS, speaker similarity) for the logs
    """
    # wer, wer clipped, mos, seconds, truncated, empty, nb samples, speaker similarity
    sums = torch.zeros(8, device=device)
    examples = []
    nb_saved = 0
    for index_batch, batch in enumerate(dataloader):
        if index_batch % world_size != rank:
            continue
        task = batch.pop("task")
        batch = {key: value.to(device) for key, value in batch.items()}
        if use_sampled_text_answer(sample_text_answer, task):
            batch, _ = sample_text_answers(
                model=model,
                processor=processor,
                batch=batch,
                max_new_tokens=sample_text_answer["max_new_tokens"],
                bfloat16=bfloat16,
                do_sample=False,
                num_beams=sample_text_answer["eval_num_beams"],
            )
        hidden, nb_text_tokens = encode_text_for_audio(model, batch, training_type=training_type, bfloat16=bfloat16)
        groups = generate_audio_greedy(
            decoder=model.decoder_audio,
            processor=processor,
            hidden=hidden,
            nb_text_tokens=nb_text_tokens,
            speaker_tokens=speaker_tokens,
            max_new_tokens=max_new_tokens,
            bfloat16=bfloat16,
            repetition_penalty=repetition_penalty,
        )
        references = reference_texts_from_batch(processor, batch)
        waveforms = decode_waveforms(audio_tokenizer, groups)
        _, transcriptions = score_wer(asr, waveforms, references, max_wer=float("inf"))
        wers = torch.tensor(
            [word_error_rate(r, t) if w is not None else 1.0 for w, r, t in zip(waveforms, references, transcriptions)],
            device=device,
        )
        mos, speaker = score_utmos(utmos, waveforms)
        mos = mos.to(device)
        sums[0] += wers.sum()
        sums[1] += wers.clamp(max=max_wer).sum()
        sums[2] += mos.sum()
        sums[3] += nb_semantic_tokens(processor, groups).sum() / SEMANTIC_TOKENS_PER_SECOND
        sums[4] += (~groups.finished).sum()
        sums[5] += sum(waveform is None for waveform in waveforms)
        sums[6] += len(references)
        if speaker is not None:
            sums[7] += speaker.to(device).sum()
        for index, (waveform, reference, transcription) in enumerate(zip(waveforms, references, transcriptions)):
            examples.append({
                "task": task.value.name, "reference": reference, "transcription": transcription,
                "wer": float(wers[index]), "mos": float(mos[index]),
                **({"speaker": float(speaker[index])} if speaker is not None else {}),
            })
            if save_audio_dir is not None and nb_saved < nb_audio_to_save and waveform is not None:
                save_audio_dir.mkdir(parents=True, exist_ok=True)
                audio_tokenizer.save_audio(waveform, str(save_audio_dir / f"rank{rank}_{nb_saved:03d}_{task.value.name}.wav"))
                nb_saved += 1
        del hidden, groups
    torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
    nb_samples = sums[6].clamp(min=1)
    metrics = {
        f"{add_suffix}_wer": (sums[0] / nb_samples).item(),
        f"{add_suffix}_wer_clipped": (sums[1] / nb_samples).item(),
        f"{add_suffix}_mos": (sums[2] / nb_samples).item(),
        f"{add_suffix}_seconds": (sums[3] / nb_samples).item(),
        f"{add_suffix}_frac_truncated": (sums[4] / nb_samples).item(),
        f"{add_suffix}_frac_empty": (sums[5] / nb_samples).item(),
        f"{add_suffix}_nb_samples": sums[6].item(),
    }
    if utmos.has_speaker:
        metrics[f"{add_suffix}_speaker"] = (sums[7] / nb_samples).item()
    return metrics, examples


def save_decoder_audio(model: PantaMultiModal, name_to_save: str) -> None:
    """ Save only the decoder_audio weights (the only trained module), in fp32, with the keys of the full model
    ("decoder_audio.*"): reloadable on top of the full model with model.load_model_safetensors (not strict).
    The tied lm_head is not saved (safetensors refuses shared tensors), it is re-tied at loading as in save_model_safetensors.
    """
    state_dict = {
        f"decoder_audio.{key}": value.detach().to("cpu", torch.float32 if value.is_floating_point() else value.dtype).contiguous()
        for key, value in model.decoder_audio.state_dict().items()
        if f"decoder_audio.{key}" not in model._tied_weights_keys
    }
    save_file(state_dict, f"{name_to_save}.safetensors")
