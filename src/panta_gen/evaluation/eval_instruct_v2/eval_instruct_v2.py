""" Text answers on the test set of audibeal74/instruct_v2_multi_modal (data/test.json, see prepare.py), one question asked
in each of the three input modalities separately: text, pictograms, speech. Only the text answer is generated.

Systems (--system):
    - panta: PantaMultiModal (base --model + optional --checkpoint from training/checkpoints, default the SFT
      grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5), same prompts as the combo training tasks (PROMPT_ANSWER_TEXT_QUESTION,
      PROMPT_ANSWER_PICTO_QUESTION + pictos, PROMPT_ANSWER_SPEECH_QUESTION + audio), beam 4 as model.generate,
      generate_text only (no picto / speech decoding). The LLM is the same in the SFT and the GRPO merged model (GRPO only
      changed the decoders), so the text answers are those of both.
    - ministral: Ministral-3-8B-Instruct-2512 without training, greedy, AAC system prompt of eval_instruct_baseline_ministral,
      with --shots 0 or N examples (data/fewshot_8.json, from the train split) given as previous user / assistant turns,
      in the same modality as the question. It cannot read pictos nor speech:
        * pictos -> their french ARASAAC lemmas joined by " | " (data/lemmas_fr.json)
        * speech -> the text of the question directly (the audio was synthesized from text_input), so the speech answer
          is the text answer (generated once, copied)

Output: eval_instruct_v2/results/<name>/results.jsonl, the keys of eval_instruct_test.py (ground_question_text,
ground_true_question_picto, ground_true_answere_text, ground_true_answere_picto, generated_text_answere_text,
generated_picto_answere_text, picto outputs null) plus the speech input: ground_question_speech,
generated_speech_answere_text (and for ministral the lemmas it was given: question_lemmas).

Usage (from src/panta_gen/evaluation/eval_instruct_v2/):
    python eval_instruct_v2.py --system panta
    python eval_instruct_v2.py --system ministral --shots 0
    python eval_instruct_v2.py --system ministral --shots 8
"""
import argparse
import json
import logging
from pathlib import Path

import numpy
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PANTA = HERE.parents[1]
DATA = HERE / "data"
LEMMA_SEPARATOR = " | "
MAX_LENGTH_TEXT = 200

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def lemmas_of(pictos: list[str], lemmas: dict[str, str]) -> list[str]:
    return [lemmas.get(p, p.removesuffix(".png")) for p in pictos]


def result_row(sample: dict, answers: dict[str, str]) -> dict:
    return {
        "index": sample["index"],
        "ground_question_text": sample["text_input"],
        "ground_true_question_picto": sample["pictos_path_input"],
        "ground_question_speech": sample["speech_path_input"],
        "ground_true_answere_text": sample["text_output"],
        "ground_true_answere_picto": sample["pictos_path_output"],
        "generated_text_answere_text": answers.get("text"),
        "generated_text_anwere_picto": None,
        "generated_picto_answere_text": answers.get("picto"),
        "generated_picto_answere_picto": None,
        "generated_speech_answere_text": answers.get("speech"),
        "generated_speech_answere_picto": None,
    }


# ----------------------------------------------------------------------------------------------------------------- Panta
# --legacy_v1: checkpoints trained before 2026-10-30 (e.g. instruct_full_model_fsdp_lr1e6_lrdec1e5, evaluated by eval_instruct_test.py)
# use the old picto pooling (replaced by PerceiverPooling in 852ab787) and the system prompt before the FALC one (e5f59f5b)
LEGACY_V1_SYSTEM_PROMPT = ("Tu es un assistant de communication alternative et augmentée. "
                           "Réponds de manière simple et brève, sans mise en forme.")


class AttentionPoolSimple(torch.nn.Module):
    """ Old pooling_image (panta_encoder.py before 852ab787): nb_tokens_per_picto softmax-weighted means of the image tokens """
    def __init__(self, hidden_dim: int, nb_tokens_per_picto: int) -> None:
        super().__init__()
        self.hidden = hidden_dim
        self.attn = torch.nn.Linear(hidden_dim, nb_tokens_per_picto, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, num_tokens, D) -> (B * nb_tokens_per_picto, D)
        weights = torch.softmax(self.attn(x), dim=1).transpose(1, 2)
        return (weights @ x).reshape(-1, self.hidden)


class Panta:
    def __init__(self, model_path: str, checkpoint: str | None, modalities: tuple[str, ...] = ("text", "picto", "speech"),
                 legacy_v1: bool = False):
        self.modalities = modalities
        from panta_gen.data_processing.prompt_instruct import (
            PROMPT_ANSWER_PICTO_QUESTION, PROMPT_ANSWER_SPEECH_QUESTION, PROMPT_ANSWER_TEXT_QUESTION, SYSTEM_PROMPT)
        from panta_gen.model.model import PantaMultiModal
        from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
        from panta_gen.processor.base_processor import PantaProcessor
        self.prompts = {"text": PROMPT_ANSWER_TEXT_QUESTION, "picto": PROMPT_ANSWER_PICTO_QUESTION, "speech": PROMPT_ANSWER_SPEECH_QUESTION}
        self.system_prompt = LEGACY_V1_SYSTEM_PROMPT if legacy_v1 else SYSTEM_PROMPT
        self.processor = PantaProcessor(audio_tokenizer=BiCodecPantaTokenizer(device="cpu"), text_model_name="mistralai/Ministral-3-8B-Instruct-2512",
                                        speech_model_str="openai/whisper-large-v3", compress_audio_ration=4)
        self.model = PantaMultiModal.from_pretrained(model_path, local_files_only=True, dtype=torch.float32)
        if legacy_v1:
            text_model = self.model.text_model
            text_model.pooling_image = AttentionPoolSimple(text_model.config.text_config.hidden_size, text_model.nb_tokens_per_picto)
        if checkpoint is not None:
            missing, unexpected = self.model.load_model_safetensors(name_to_load=str(PANTA / "training" / "checkpoints" / checkpoint))
            assert not unexpected, unexpected
            assert not any("pooling_image" in key for key in missing), "pooling_image not loaded (use --legacy_v1 or not)"
        self.model.to(device="cuda", dtype=torch.float32).eval()

    def encode(self, modality: str, sample: dict) -> dict:
        content = [{"type": "text", "text": self.prompts[modality] + (sample["text_input"] if modality == "text" else "")}]
        if modality == "picto":
            content.append({"type": "pictos", "pictos_path": sample["pictos_path_input"]})
        if modality == "speech":
            content.append({"type": "audio", "speech_path": sample["speech_path_input"]})
        text, audio_features = self.processor.apply_chat_template(inputs=[{"role": "user", "content": content}], system_prompt=self.system_prompt)
        kwargs = {"images": [sample["pictos_path_input"]]} if modality == "picto" else {}
        inputs = self.processor(text=[text], return_tensors="pt", truncation=True, max_length=self.processor.model_max_length, **kwargs)
        inputs = {key: value for key, value in inputs.items() if torch.is_tensor(value)}
        if modality == "speech":
            inputs["input_features"] = audio_features[0]["input_features"]
            inputs["attention_mask_audio_encoder"] = audio_features[0]["attention_mask"]
        return {key: value.to(device="cuda", dtype=torch.float32) if value.is_floating_point() else value.to("cuda") for key, value in inputs.items()}

    @torch.no_grad()
    def answer(self, modality: str, sample: dict) -> str:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            inputs = self.encode(modality, sample)
            output = self.model.generate(processor=self.processor, **inputs, generate_text=True,
                                         output_picto=False, output_speech=False, max_length_text=MAX_LENGTH_TEXT)
        # output["text"] holds only the generated tokens (no prompt), as in eval_instruct_test.py
        return self.processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0].strip()

    def run(self, sample: dict) -> dict:
        return result_row(sample, {modality: self.answer(modality, sample) for modality in self.modalities})


# ------------------------------------------------------------------------------------------------------------- Ministral
def transcribe_all(samples: list[dict]) -> dict[str, str]:
    """ Whisper large-v3 transcriptions of the speech questions, cached in data/transcriptions_whisper.json """
    cache = DATA / "transcriptions_whisper.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from transformers import pipeline
    from panta_gen.data_processing.utils import audio_preprocess
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",  # HF cache (pre_trained_weights/openai only has the feature extractor)
                   torch_dtype=torch.float16, device="cuda")
    transcriptions = {}
    for sample in tqdm(samples, desc="whisper"):
        # no ffmpeg on the nodes: load + resample to 16 kHz with the repo loader (as the Panta speech input)
        audio = audio_preprocess(audio_path=sample["speech_path_input"], sample_rate_expected=16_000)
        out = asr({"raw": numpy.asarray(audio, dtype=numpy.float32), "sampling_rate": 16_000}, generate_kwargs={"language": "french", "task": "transcribe"})
        transcriptions[str(sample["index"])] = out["text"].strip()
    cache.write_text(json.dumps(transcriptions, ensure_ascii=False, indent=1))
    del asr
    torch.cuda.empty_cache()
    return transcriptions


class Ministral:
    def __init__(self, shots: int):
        from panta_gen.evaluation.eval_instruct_baseline_ministral import PROMPT_TEXT_QUESTION_AAC, SYSTEM_PROMPT_AAC, load_baseline
        # local copy of Ministral-3-8B-Instruct-2512 (not in the HF cache of the nodes)
        import panta_gen.evaluation.eval_instruct_baseline_ministral as baseline
        baseline.TEXT_MODEL_NAME = str(PANTA / "pre_trained_weights" / "mistralai" / "Ministral-3-8B-Instruct-2512")
        self.model, self.tokenizer = load_baseline(torch.device("cuda"))
        self.system_prompt = SYSTEM_PROMPT_AAC
        self.lemmas = json.loads((DATA / "lemmas_fr.json").read_text())
        # Same answer instruction for the three modalities (short simple sentence), only the question presentation changes
        self.prompts = {
            "text": PROMPT_TEXT_QUESTION_AAC,
            "picto": ("La question suivante a été écrite en pictogrammes. Chaque pictogramme est représenté par son lemme en "
                      f"français, les lemmes sont séparés par \"{LEMMA_SEPARATOR.strip()}\". Le pictogramme \"question\" indique "
                      "que c'est une question. " + PROMPT_TEXT_QUESTION_AAC),
            "speech": ("La question suivante a été posée à l'oral, voici sa transcription automatique (elle peut contenir des "
                       "erreurs). " + PROMPT_TEXT_QUESTION_AAC),
        }
        self.shots = json.loads((DATA / "fewshot_8.json").read_text())[:shots]

    def question(self, modality: str, sample: dict, transcription: str | None = None) -> str:
        if modality == "picto":
            return LEMMA_SEPARATOR.join(lemmas_of(sample["pictos_path_input"], self.lemmas))
        if modality == "speech" and transcription is not None:
            return transcription
        return sample["text_input"]

    @torch.no_grad()
    def answer(self, modality: str, question: str) -> str:
        messages = [{"role": "system", "content": self.system_prompt}]
        for shot in self.shots:
            messages += [{"role": "user", "content": self.prompts[modality] + self.question(modality, shot)},
                         {"role": "assistant", "content": shot["text_output"]}]
        messages.append({"role": "user", "content": self.prompts[modality] + question})
        inputs = self.tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt", return_dict=True)
        input_ids = inputs["input_ids"].to("cuda")
        output = self.model.generate(input_ids=input_ids, attention_mask=inputs["attention_mask"].to("cuda"),
                                     max_new_tokens=MAX_LENGTH_TEXT, do_sample=False)
        return self.tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()

    def run(self, sample: dict) -> dict:
        answers = {"text": self.answer("text", self.question("text", sample)),
                   "picto": self.answer("picto", self.question("picto", sample))}
        answers["speech"] = answers["text"]  # speech question = its text (no ASR)
        row = result_row(sample, answers)
        row["question_lemmas"] = self.question("picto", sample)
        return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=["panta", "ministral"], required=True)
    parser.add_argument("--shots", type=int, default=0, help="ministral: number of few-shot examples (0 to 8)")
    parser.add_argument("--model", default=str(PANTA / "pre_trained_weights" / "instruct_merged_fp32"))
    parser.add_argument("--checkpoint", default="grid2_mt_llm5e-7_audio5e-5_picto5e-6_w1.5")
    parser.add_argument("--name", default=None, help="Output folder name in results/")
    parser.add_argument("--modalities", nargs="+", choices=["text", "picto", "speech"], default=["text", "picto", "speech"],
                        help="panta: input modalities to evaluate (skipped ones are null), e.g. text picto for a checkpoint without "
                             "trained audio_adapter")
    parser.add_argument("--legacy_v1", action="store_true",
                        help="panta: checkpoint from before 2026-10-30 (old AttentionPoolSimple pooling + non-FALC system prompt)")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--transcribe_only", action="store_true", help="Only build data/transcriptions_whisper.json")
    args = parser.parse_args()
    if args.transcribe_only:
        transcribe_all(json.loads((DATA / "test.json").read_text()))
        return

    samples = json.loads((DATA / "test.json").read_text())[:args.max_examples]
    if args.system == "panta":
        name = args.name or f"panta_{args.checkpoint or Path(args.model).name}"
        system = Panta(args.model, args.checkpoint, tuple(args.modalities), args.legacy_v1)
        run = system.run
    else:
        assert 0 <= args.shots <= 8
        name = args.name or f"ministral_3_8b_instruct_{args.shots}shot"
        system = Ministral(args.shots)
        run = system.run
    output = HERE / "results" / name / "results.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"{name}: {len(samples)} questions -> {output}")
    with open(output, "w") as f:
        for sample in tqdm(samples):
            row = run(sample)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if sample["index"] < 3:
                logging.info(json.dumps(row, ensure_ascii=False))
    logging.info(f"Done: {output}")


if __name__ == "__main__":
    main()
