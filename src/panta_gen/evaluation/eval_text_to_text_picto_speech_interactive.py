""" Interactive evaluation of the text2textpictospeech task: a question is typed, the model answers in text,
pictograms and speech. Runs on cpu by default.

Usage (from src/panta_gen/evaluation/):
    python eval_text_to_text_picto_speech_interactive.py
    python eval_text_to_text_picto_speech_interactive.py -q "Comment faire des crêpes ?"
    python eval_text_to_text_picto_speech_interactive.py --voice nadine.wav --device cuda

All outputs are saved in one place: <output_folder>/<checkpoint>/<index>/ (answer.txt, pictos.txt, picto.png,
speech.wav), plus one line per question in <output_folder>/<checkpoint>/results.jsonl. By default <output_folder> is
src/panta_gen/evaluation/text2textpictospeech_interactive, and indexes continue from previous runs (nothing is overwritten).
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch

from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_TEXT_QUESTION, SYSTEM_PROMPT
from panta_gen.evaluation.speaker_tokens import SPEAKER_TOKENS
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

TEXT_MODEL_NAME = "mistralai/Ministral-3-8B-Instruct-2512"
NB_TOKENS_PER_PICTO = 4


def load_model_instruct(
        checkpoint_name: str,
        device: torch.device,
        base: str = "instruct",
        dtype: torch.dtype | None = None
    ) -> PantaMultiModal:
    """ Build the instruct architecture and load the weights of a training checkpoint (training/checkpoints/<name>.safetensors)

    Args:
        checkpoint_name (str): Name of the checkpoint without the .safetensors extension
        device (torch.device): Device to use
        base (str): Architecture (pre_trained_weights/<base>), its weights are replaced by the ones of the checkpoint.
            instruct_fp32 is the architecture of the current trainings (perceiver pooling, speech encoder)
        dtype (torch.dtype | None): dtype of the model (None: the one of the base config)

    Returns:
        PantaMultiModal: Model in eval mode
    """
    current_path = Path(__file__).resolve().parent
    checkpoint_path = current_path.parent / "training" / "checkpoints" / checkpoint_name
    # Not with_suffix: checkpoint names can contain dots (e.g. ..._w1.5_...)
    if not Path(f"{checkpoint_path}.safetensors").exists():
        raise FileNotFoundError(f"Checkpoint {checkpoint_path}.safetensors not found")
    kwargs = {"dtype": dtype} if dtype is not None else {}
    model = PantaMultiModal.from_pretrained(str(current_path.parent / "pre_trained_weights" / base), local_files_only=True, **kwargs)
    # Tied weights (lm_head of the decoders) are not saved by save_model_fsdp: they are shared with embed_tokens
    missing, unexpected = model.load_model_safetensors(str(checkpoint_path))
    missing = [key for key in missing if key not in model._tied_weights_keys]
    if missing:
        logging.warning(f"{len(missing)} missing keys in the checkpoint (kept from pre_trained_weights/{base}): {missing[:10]}")
    if unexpected:
        logging.warning(f"{len(unexpected)} unexpected keys in the checkpoint (ignored): {unexpected[:10]}")
    model.to(device)
    model.eval()
    return model


def build_inputs(question: str, processor: PantaProcessor) -> dict[str, torch.Tensor]:
    """ Same prompt as TextToTextPictoSpeechInstructCollate, without the assistant answer """
    return processor(
        text=[
            processor.apply_chat_template(
                inputs=[
                    {"role": "user", "content": [{"type": "text", "text": PROMPT_ANSWER_TEXT_QUESTION + question}]},
                ], system_prompt=SYSTEM_PROMPT
            )[0]
        ],
        return_tensors="pt",
        truncation=True,
        max_length=processor.model_max_length,
    )


@torch.no_grad()
def answer_question(
        model: PantaMultiModal,
        processor: PantaProcessor,
        question: str,
        global_tokens: torch.Tensor,
        output_folder: Path,
        device: torch.device,
        args: argparse.Namespace
    ) -> None:
    """ Generate the answer in the three modalities and save it in output_folder, a summary is appended to
    output_folder.parent / results.jsonl """
    os.makedirs(output_folder, exist_ok=True)
    inputs = build_inputs(question=question, processor=processor)
    start = time.time()
    output = model.generate(
        processor=processor,
        input_ids=inputs["input_ids"].to(device),
        attention_mask=inputs["attention_mask"].to(device),
        generate_text=True,
        output_picto=True,
        output_speech=True,
        global_tokens=global_tokens.to(device),
        max_length_text=args.max_length_text,
        max_length_audio=args.max_length_audio,
        max_length_picto=args.max_length_picto,
    )
    logging.info(f"Generation done in {time.time() - start:.1f}s")

    # Text
    text = processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0]
    (output_folder / "answer.txt").write_text(question + "\n\n" + text)

    # Pictograms (decode_picto saves the concatenated image in <folder>/0.png)
    pictos = processor.decode_picto(output["picto"], remove_special_token=True)[0]
    (output_folder / "pictos.txt").write_text("\n".join(str(picto) for picto in pictos))
    if pictos:
        processor.decode_picto(output["picto"], remove_special_token=True, save_image=True, folder_path=str(output_folder))
        os.replace(output_folder / "0.png", output_folder / "picto.png")

    # Speech (decode_audio saves the audio in <folder>/0.wav)
    processor.decode_audio(
        global_tokens=[global_tokens[0]],
        semantic_tokens=[output["audio"]["audio"][0]],
        save_audio=True,
        folder_path=str(output_folder)
    )
    os.replace(output_folder / "0.wav", output_folder / "speech.wav")
    # Keep the generated audio tokens to decode them again later (e.g. with another BiCodec) without the llm
    torch.save({"global_tokens": global_tokens[0].cpu(), "semantic_tokens": output["audio"]["audio"][0].cpu()}, output_folder / "speech_tokens.pt")

    with open(output_folder.parent / "results.jsonl", "a") as f:
        f.write(json.dumps({
            "index": output_folder.name,
            "question": question,
            "text": text,
            "pictos": [str(picto) for picto in pictos],
            "picto_image": str(output_folder / "picto.png") if pictos else None,
            "speech": str(output_folder / "speech.wav"),
            "bicodec": args.bicodec or "model.safetensors",
        }, ensure_ascii=False) + "\n")

    print(f"\n=== Texte ===\n{text}")
    print(f"\n=== Pictogrammes ({len(pictos)}) ===\n{' '.join(str(picto) for picto in pictos)}")
    print(f"\n=== Sorties sauvegardées dans {output_folder} (answer.txt, pictos.txt, picto.png, speech.wav, speech_tokens.pt, ../results.jsonl) ===\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Interactive evaluation of text2textpictospeech")
    parser.add_argument("--checkpoint", "-c", default="instruct_full_model_fsdp_step_1000", type=str,
                        help="Name of the checkpoint in training/checkpoints, without .safetensors")
    parser.add_argument("--question", "-q", default=None, type=str,
                        help="Single question (non interactive). If not given, questions are read from stdin")
    parser.add_argument("--voice", default=None, type=str,
                        help="Wav file used to extract the speaker (global) tokens. Default: SPEAKER_TOKENS")
    parser.add_argument("--bicodec", default=None, type=str,
                        help="Fine-tuned BiCodec weights in pre_trained_weights/bicodec/BiCodec (e.g. val_loss_46_lr_315.safetensors). "
                             "Default: original BiCodec (model.safetensors), the one used to tokenize the training data")
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--output_folder", "-o", default=str(Path(__file__).resolve().parent / "text2textpictospeech_interactive"), type=str)
    parser.add_argument("--max_length_text", default=200, type=int)
    parser.add_argument("--max_length_picto", default=100, type=int)
    parser.add_argument("--max_length_audio", default=1500, type=int)
    args = parser.parse_args()

    device = torch.device(args.device)
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device=device),
        text_model_name=TEXT_MODEL_NAME,
        nb_tokens_per_picto=NB_TOKENS_PER_PICTO,
    )
    if args.bicodec is not None:
        logging.info(f"Loading fine-tuned BiCodec {args.bicodec}")
        processor.audio_tokenizer.tokenizer.load_trained_model(path_to_model=args.bicodec)
    logging.info(f"Loading checkpoint {args.checkpoint} on {device}")
    model = load_model_instruct(checkpoint_name=args.checkpoint, device=device)

    if args.voice is not None:
        global_tokens, _ = processor.encode_audio([args.voice])
        global_tokens = torch.stack(global_tokens).reshape(1, -1)
    else:
        # SPEAKER_TOKENS are the raw BiCodec codes (nadine voice): the model vocabulary shifts them by speaker_offset,
        # as done in process_input at training and in encode_with_padding for --voice
        global_tokens = (SPEAKER_TOKENS + processor.audio_tokenizer.speaker_offset).reshape(1, -1)

    output_root = Path(args.output_folder) / args.checkpoint
    os.makedirs(output_root, exist_ok=True)
    # Continue the numbering of previous runs to never overwrite an answer
    index = max([int(path.name) for path in output_root.iterdir() if path.is_dir() and path.name.isdigit()], default=-1) + 1
    if args.question is not None:
        answer_question(model, processor, args.question, global_tokens, output_root / str(index), device, args)
    else:
        while True:
            try:
                question = input("Question (vide ou Ctrl-D pour quitter) > ").strip()
            except EOFError:
                break
            if not question:
                break
            answer_question(model, processor, question, global_tokens, output_root / str(index), device, args)
            index += 1
