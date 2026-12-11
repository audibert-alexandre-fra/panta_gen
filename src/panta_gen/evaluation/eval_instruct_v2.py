""" Inference / reference folders on the HF dataset audibeal74/instruct_v2_multi_modal (one split, test by default).

Five modes, each writes a flat folder of <n>.wav / <n>.txt pairs (<n> = index of the sample in the split) plus a
results.jsonl (one line per sample):
    - ground_truth: the reference of the dataset, audio_output -> <n>.wav (written at the dataset sampling rate) and
      text_output -> <n>.txt. No model.
    - copy: the model copies the expected answer text_output (no text generation, collate Text2AllInferTranscribe, prompt
      PROMPT_INSTRUCT_COPY_SPEECH, the training prompt of text2speech) and produces its pictograms and speech (both from
      this prompt). <n>.txt = the copied text.
    - question: the model answers the text question text_input (text2textpictospeech, SYSTEM_PROMPT +
      PROMPT_ANSWER_TEXT_QUESTION, same as eval_instruct_test.py), then produces the pictograms and speech of its answer.
      <n>.txt = the generated answer.
    - picto_question: the model answers the picto question pictos_input (picto2textpictospeech, collate
      PictoToAllInferInstruct, SYSTEM_PROMPT + PROMPT_ANSWER_PICTO_QUESTION), then produces the pictograms and speech of its
      answer. <n>.txt = the generated answer. Same as question, but from pictograms instead of text.
    - speech_question: the model answers the spoken question audio_input (speech2textpictospeech, collate
      SpeechToAllInferInstruct, SYSTEM_PROMPT + PROMPT_ANSWER_SPEECH_QUESTION + Whisper features), then produces the
      pictograms and speech of its answer. <n>.txt = the generated answer. Same as question, but from speech.
The voice of the model is the fixed one (SPEAKER_TOKENS), the speech is decoded by BiCodec at 16 kHz.
Text and pictograms: beam search (4 beams). Speech (decoder_audio), --audio_decoding:
    - greedy (default): AUDIO_GENERATION_GREEDY (model.py)
    - sampling: AUDIO_GENERATION_SAMPLING, the sampling of commit 000708f9 (T=0.7, top_p=0.9, top_k=50, repetition
      penalty 1.15). The torch seed is set to --seed + <n> before each sample, so a stopped run continued later gives the
      same audio. The folders get the suffix _sampling (<mode>_<checkpoint>_sampling), the greedy ones are not touched.

Usage (from src/panta_gen/evaluation/):
    python eval_instruct_v2.py ground_truth
    python eval_instruct_v2.py copy --checkpoint final
    python eval_instruct_v2.py question --checkpoint final [--max_examples n] [--device cuda] [--split test]
    python eval_instruct_v2.py picto_question --checkpoint final
    python eval_instruct_v2.py speech_question --checkpoint final
    python eval_instruct_v2.py copy --checkpoint final --audio_decoding sampling [--seed 0]

<checkpoint> is the name of the checkpoint in training/checkpoints, without .safetensors.

Outputs in eval_instruct_v2/<split>/<folder>/, <folder> = ground_truth or <mode>_<checkpoint>.
Nothing is ever overwritten: a sample whose <n>.wav and <n>.txt already exist is skipped (so a stopped run is continued by
the same command) and results.jsonl is appended.
"""
import argparse
import io
import json
import logging
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from tqdm import tqdm

from panta_gen.data_processing.collate_infer import (
    FixedVoiceInferCollate, PictoToAllInferInstruct, SpeechToAllInferInstruct, Text2AllInferTranscribe
)
from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_COPY_SPEECH
from panta_gen.evaluation.eval_copy_test import generate_copy
from panta_gen.evaluation.eval_instruct_test import (
    BASE, DTYPE, MAX_LENGTH_AUDIO, MAX_LENGTH_PICTO, MAX_LENGTH_TEXT, build_inputs_text, generate, save_audio, to_picto_path
)
from panta_gen.model.model import AUDIO_GENERATION_GREEDY, AUDIO_GENERATION_SAMPLING, PantaMultiModal
from panta_gen.evaluation.eval_text_to_text_picto_speech_interactive import (
    NB_TOKENS_PER_PICTO, TEXT_MODEL_NAME, load_model_instruct
)
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.training.utils import get_available_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

REPO_ID = "audibeal74/instruct_v2_multi_modal"
CURRENT_PATH = Path(__file__).resolve().parent
OUTPUT_FOLDER = CURRENT_PATH / "eval_instruct_v2"
MODES = ("ground_truth", "copy", "question", "picto_question", "speech_question")
COMPRESS_AUDIO_RATIO = 4
AUDIO_DECODINGS = {"greedy": AUDIO_GENERATION_GREEDY, "sampling": AUDIO_GENERATION_SAMPLING}


def load_split(split: str) -> list[dict]:
    """ Rows of the split (parquet files of the HF dataset, audio kept as encoded bytes) """
    files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    assert files, f"No parquet file for the split {split} in {REPO_ID}"
    rows = []
    for file in files:
        rows.extend(pq.read_table(hf_hub_download(REPO_ID, file, repo_type="dataset")).to_pylist())
    return rows


@torch.no_grad()
def generate_from_collate(
        model: PantaMultiModal,
        processor: PantaProcessor,
        collate: FixedVoiceInferCollate,
        sample: dict,
        device: torch.device,
        audio_generation_kwargs: dict | None = None
    ) -> dict:
    """ Text (generated) + pictograms + speech of one sample, built by a FixedVoiceInferCollate (voice and generate_text
    come from the collate) """
    data, _ = collate([sample])
    dtype = next(model.parameters()).dtype
    data = {
        key: (value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device))
        if torch.is_tensor(value) else value
        for key, value in data.items()
    }
    output = model.generate(
        processor=processor,
        **data,
        output_picto=True,
        output_speech=True,
        max_length_text=MAX_LENGTH_TEXT,
        max_length_audio=MAX_LENGTH_AUDIO,
        max_length_picto=MAX_LENGTH_PICTO,
        audio_generation_kwargs=audio_generation_kwargs,
    )
    return {
        "text": processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0],
        "picto": to_picto_path(processor.decode_picto(output["picto"], remove_special_token=True)[0]),
        "audio": output["audio"]["audio"][0],
    }


def already_done(folder: Path, index: int) -> bool:
    return (folder / f"{index}.wav").exists() and (folder / f"{index}.txt").exists()


def main(mode: str, checkpoint_name: str | None, split: str, max_examples: int | None, device: torch.device | None,
         audio_decoding: str = "greedy", seed: int = 0) -> Path:
    assert mode in MODES, mode
    assert (mode == "ground_truth") == (checkpoint_name is None), "--checkpoint is required for every mode but for ground_truth"
    dataset = load_split(split)
    if max_examples is not None:
        dataset = dataset[:max_examples]
    assert audio_decoding in AUDIO_DECODINGS, audio_decoding
    audio_kwargs = AUDIO_DECODINGS[audio_decoding]
    # ground_truth does not depend on the decoding: always the same folder
    suffix = "_sampling" if audio_decoding == "sampling" and mode != "ground_truth" else ""
    folder = OUTPUT_FOLDER / split / (mode if mode == "ground_truth" else f"{mode}_{checkpoint_name}{suffix}")
    folder.mkdir(parents=True, exist_ok=True)
    todo = [index for index in range(len(dataset)) if not already_done(folder, index)]
    logging.info(f"{folder}: {len(dataset) - len(todo)} samples already done, {len(todo)} to do")
    results_path = folder / "results.jsonl"
    if not todo:
        return results_path

    if mode != "ground_truth":
        device = device if device is not None else get_available_device()
        processor = PantaProcessor(
            audio_tokenizer=BiCodecPantaTokenizer(device=device),
            text_model_name=TEXT_MODEL_NAME,
            nb_tokens_per_picto=NB_TOKENS_PER_PICTO,
            # 1 audio token per 4 Whisper frames, as in training (compresse_ratio of the configs, the default 2 is wrong)
            compress_audio_ration=COMPRESS_AUDIO_RATIO,
        )
        logging.info(f"Loading checkpoint {checkpoint_name} on {device}")
        model = load_model_instruct(checkpoint_name=checkpoint_name, device=device, base=BASE, dtype=DTYPE)
        # Fixed voice (SPEAKER_TOKENS + speaker_offset), copy prompt of the text2speech training
        collate = Text2AllInferTranscribe(processor, prompt=PROMPT_INSTRUCT_COPY_SPEECH)
        global_tokens = collate.global_tokens.reshape(1, -1).to(device)
        picto_collate = PictoToAllInferInstruct(processor)
        speech_collate = SpeechToAllInferInstruct(processor)

    for index in tqdm(todo):
        sample = dataset[index]
        result = {
            "index": index,
            "source": sample.get("source"),
            "question": sample["text_input"],
            "ground_true_answer": sample["text_output"],
            "ground_true_picto": to_picto_path(sample["pictos_output"] or []),
        }
        if mode == "picto_question":
            result["question_picto"] = to_picto_path(sample["pictos_input"] or [])
        if mode == "ground_truth":
            audio, sampling_rate = sf.read(io.BytesIO(sample["audio_output"]["bytes"]))
            sf.write(folder / f"{index}.wav", audio, sampling_rate)
            (folder / f"{index}.txt").write_text(sample["text_output"])
        else:
            result["audio_decoding"] = {"name": audio_decoding, **audio_kwargs}
            if audio_decoding == "sampling":
                result["audio_decoding"]["seed"] = seed + index
                torch.manual_seed(seed + index)
            if mode == "copy":
                output = generate_copy(model, processor, collate, sample["text_output"], device, audio_kwargs)
            elif mode == "picto_question":
                output = generate_from_collate(model, processor, picto_collate, {"pictos_path_input": result["question_picto"]}, device, audio_kwargs)
                result["generated_answer"] = output["text"]
            elif mode == "speech_question":
                # The collate reads a file: the question audio of the dataset is written to a temporary wav
                audio, sampling_rate = sf.read(io.BytesIO(sample["audio_input"]["bytes"]))
                with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_wav:
                    sf.write(tmp_wav.name, audio, sampling_rate)
                    output = generate_from_collate(model, processor, speech_collate, {"speech_path_input": tmp_wav.name}, device, audio_kwargs)
                result["generated_answer"] = output["text"]
            else:
                output = generate(model, processor, build_inputs_text(sample["text_input"], processor), global_tokens, True, device, audio_kwargs)
                result["generated_answer"] = output["text"]
            save_audio(processor, global_tokens, output, folder, index)
            result["generated_picto"] = output["picto"]
        with open(results_path, "a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    logging.info(f"Done: {folder}")
    return results_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=f"Reference / inference folders on {REPO_ID}")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--checkpoint", type=str, default=None, help="Name in training/checkpoints, without .safetensors")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_examples", type=int, default=None, help="Only the first n samples of the split")
    parser.add_argument("--audio_decoding", choices=tuple(AUDIO_DECODINGS), default="greedy",
                        help="Decoding of the speech: greedy (default) or sampling (commit 000708f9), folders suffixed _sampling")
    parser.add_argument("--seed", type=int, default=0, help="Sampling only: the seed of sample <n> is seed + n")
    parser.add_argument("--device", type=str, default=None, help="cpu, cuda, ... (default: available device)")
    args = parser.parse_args()
    main(
        mode=args.mode,
        checkpoint_name=args.checkpoint,
        split=args.split,
        max_examples=args.max_examples,
        device=torch.device(args.device) if args.device is not None else None,
        audio_decoding=args.audio_decoding,
        seed=args.seed,
    )
