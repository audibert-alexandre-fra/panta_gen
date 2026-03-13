""" Utility functions for Panta evaluation"""
import os
import re
import unicodedata
from nltk import text
import sacrebleu
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
import nltk
from jiwer import wer
import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
from panta_gen.data_processing.utils import audio_preprocess
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')


def normalize_text(text: str) -> str:
    # Lowercase
    text = text.lower()
    # Remove accents
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def evaluate_text_generation(
    ground_true: list[str],
    generated: list[str],
) -> dict[str, float]:
    """ Fonction to evaluate text generation

    Args:
        ground_true (list[str]): Text ground True
        generated (list[str]): Text generated

    Returns:
        dict[str, float]: metrics outputs
    """
    ground_true = [normalize_text(t) for t in ground_true]
    generated = [normalize_text(t) for t in generated]
    # Format to sacrebleu
    ground_true_list = [[gt] for gt in ground_true]
    ground_true_sacre_bleu = list(zip(*ground_true_list))
    bleu = sacrebleu.corpus_bleu(
        generated,
        ground_true_sacre_bleu,
        tokenize="intl"  # Recommande for French
    )

    # METEOR
    meteor_scores = []
    for hyp, ref in zip(generated, ground_true_sacre_bleu[0]):
        tokenized_hyp = word_tokenize(hyp, language="french")
        tokenized_refs = [word_tokenize(ref, language="french")]
        score = meteor_score(references=tokenized_refs, hypothesis=tokenized_hyp)
        meteor_scores.append(score)
    # Average Méteor
    average_meteor = sum(meteor_scores) / len(meteor_scores)
    return {
        "BLEU": bleu.score / 100,
        "METEOR": average_meteor,
        "WER": wer(ground_true, generated) # Compute wer with Distance de Levenshtein
    }


def evaluate_picto_generation(
    ground_true: list[list[str]],
    generated: list[list[str]],
) -> dict[str, float]:
    """ Fonction to evaluate pictogram generation

    Args:
        ground_true (list[list[str]]): list of list of pictogramm
        generated (list[list[str]]): list of list of pictogramm

    Returns:
        dict[str, float]: Dict with name of metrics and value
    """
    # Format to sacrebleu
    ground_true_sacre_bleu = [[" ".join(gt)] for gt in ground_true]
    generated_sacre_bleu = [" ".join(gt) for gt in generated]
    ground_true_sacre_bleu = list(zip(*ground_true_sacre_bleu))
    bleu = sacrebleu.corpus_bleu(
        generated_sacre_bleu,
        ground_true_sacre_bleu,
        tokenize="none" # We defined the tokenization trought steps
    )
    ground_true_meteor = [[gt] for gt in ground_true]
    meteor_scores = []
    for hyp, ref_list in zip(generated, ground_true_meteor):
        score = meteor_score(references=ref_list, hypothesis=hyp)
        meteor_scores.append(score)
    wer_ground_true = list(ground_true_sacre_bleu[0])
    return {
        "BLEU": bleu.score / 100,
        "METEOR": sum(meteor_scores) / len(meteor_scores),
        "WER": wer(wer_ground_true, generated_sacre_bleu)
    }


def evaluate_audio_generation(
    ground_true_folder_path: str,
    generated_true_folder_path: str,
) -> dict[str, float]:
    """ Compare speech generation

    Args:
        ground_true_folder_path (str): Path for the ground truth
        generated_true_folder_path (str): Path for the enerated folder

    Returns:
        dict[str, float]: _description_
    """
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
    all_similarity = []
    for file_name in os.listdir(ground_true_folder_path):
        path_ground_true = os.path.join(ground_true_folder_path, file_name)
        path_generated = os.path.join(generated_true_folder_path, file_name)
        ground_true = audio_preprocess(path_ground_true, sample_rate_expected=16000)
        generated = audio_preprocess(path_generated, sample_rate_expected=16000)
        inputs = feature_extractor([ground_true, generated], sampling_rate=16000, return_tensors="pt", padding=True)
        embeddings = model(**inputs).embeddings
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        sim = torch.cosine_similarity(embeddings[0:1].detach().cpu(), embeddings[1:2].detach().cpu())
        all_similarity.append(sim[0])
    return {
        "Similarity": sum(all_similarity) / len(all_similarity)
    }


def evaluate_text_speech(generated_true_folder_path: str, text_groud_true: dict):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model_id = "openai/whisper-large-v3-turbo"

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )
    all_ground_true = []
    all_generated = []
    for file_name in os.listdir(generated_true_folder_path):
        path_generated = os.path.join(generated_true_folder_path, file_name)
        result = pipe(path_generated, return_timestamps="word")
        generated = result["text"]
        ground_true = text_groud_true[file_name]
        all_ground_true.append(ground_true)
        all_generated.append(generated)
    return evaluate_text_generation(ground_true=all_ground_true, generated=all_generated)


def eval_audio_generation(
    ground_true_folder_path: str,
    generated_true_folder_path: str,
    text_groud_true: dict,
):
    similarity_score = evaluate_audio_generation(ground_true_folder_path=ground_true_folder_path, generated_true_folder_path=generated_true_folder_path)
    generated_eval = evaluate_text_speech(generated_true_folder_path=generated_true_folder_path, text_groud_true=text_groud_true)
    ground_true_eval = evaluate_text_speech(generated_true_folder_path=ground_true_folder_path, text_groud_true=text_groud_true)
    generated_eval = {'generated_' + k: v for k, v in generated_eval.items()}
    ground_true_eval = {'ground_true_' + k: v for k, v in ground_true_eval.items()}
    similarity_score.update(generated_eval)
    similarity_score.update(ground_true_eval)
    return similarity_score
        

if __name__ == "__main__":
    evaluate_text_speech()