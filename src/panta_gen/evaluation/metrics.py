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
from bert_score import score as bert_score
from unidecode import unidecode
import os
os.environ["HF_HUB_OFFLINE"] = "1"
BERTSCORE_REFERENCE = 0.2675
# Full local copy of camembert-base (with tokenizer.json): with transformers 5.0, a HF cache holding only
# sentencepiece.bpe.model fails to build the CamemBERT tokenizer ("'str' object cannot be converted to 'PyTuple'")
_LOCAL_CAMEMBERT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pre_trained_weights", "camembert-base")
BERTSCORE_MODEL = _LOCAL_CAMEMBERT if os.path.isdir(_LOCAL_CAMEMBERT) else "camembert-base"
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


import re
import unicodedata
from jiwer import wer, cer

DISFLUENCES = re.compile(
    r"\b(euh+|hum+|hm+|mh+|bah|ben|voilà quoi|genre|en fait)\b",
    re.IGNORECASE,
)
BALISES = re.compile(r"xx\w*xx", re.IGNORECASE)

DISFLUENCES = re.compile(
    r"\b(euh+|hum+|hm+|mh+|bah|ben|voilà quoi|genre|en fait)\b",
    re.IGNORECASE,
)
BALISES = re.compile(r"xx\w*xx", re.IGNORECASE)

# Caractères accentués français "légitimes" à préserver
FRENCH_CHARS = set("àâäéèêëïîôöùûüÿçœæ")

def clean_char(c: str) -> str:
    """Garde les lettres ASCII et les accents français, translittère le reste."""
    if c.isalpha() and c.lower() not in FRENCH_CHARS and ord(c) > 127:
        return unidecode(c)
    return c

def normalize(text: str) -> str:
    text = BALISES.sub("", text)
    text = DISFLUENCES.sub("", text)
    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = unicodedata.normalize("NFC", text)
    text = "".join(clean_char(c) for c in text)
    text = text.replace("-", " ")
    text = re.sub(r"[^\w\s']", "", text)
    text = re.sub(r"'\s*", "' ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

import json
from jiwer import wer, cer


def safe_wer(ref: str, hyp: str) -> float:
    return wer([ref], [hyp])


def safe_cer(ref: str, hyp: str) -> float:
    return cer([ref], [hyp])


def evaluate_asr(
    ground_true: list[str],
    generated: list[str],
    clip: float = 1.0,
) -> dict[str, float]:
    # Normalize
    refs_raw = [normalize(t) for t in ground_true]
    hyps_raw = [normalize(t) for t in generated]

    # Filtre les références vides (comme dans le script Canary)
    refs, hyps = [], []
    n_empty_refs = 0
    for r, h in zip(refs_raw, hyps_raw):
        if len(r.strip()) == 0:
            n_empty_refs += 1
            continue
        refs.append(r)
        hyps.append(h)

    cases = []
    hyps_clipped = []
    for ref, hyp in zip(refs, hyps):
        w = safe_wer(ref, hyp)
        c = safe_cer(ref, hyp)

        was_clipped = w > clip
        hyp_clipped = "" if was_clipped else hyp

        cases.append({
            "reference": ref,
            "hypothesis": hyp,
            "hypothesis_clipped": hyp_clipped,
            "wer": min(w, clip),
            "cer": min(c, clip),
            "was_clipped": was_clipped,
        })
        hyps_clipped.append(hyp_clipped)

    n_clipped = sum(c["was_clipped"] for c in cases)

    results = {
        "WER": wer(refs, hyps),
        "CER": cer(refs, hyps),
        "WER_clipped": wer(refs, hyps_clipped),
        "CER_clipped": cer(refs, hyps_clipped),
        "n_clipped": n_clipped,
        "clipped_ratio": n_clipped / len(refs) if refs else 0.0,
        "n_empty_refs": n_empty_refs,
        "cases": cases,
    }
    return {
        "WER": results["WER"],
        "CER": results["CER"],
        "WER_clipped": results["WER_clipped"],
        "CER_clipped": results["CER_clipped"],
        "clipped_ratio": results["clipped_ratio"],
    }, results


def evaluate_text_generation(
    ground_true: list[str],
    generated: list[str],
) -> dict[str, float]:
    """Fonction to evaluate text generation
    Args:
        ground_true (list[str]): Text ground True
        generated (list[str]): Text generated
    Returns:
        dict[str, float]: metrics outputs
    """
    ground_true = [normalize(t) for t in ground_true]
    generated = [normalize(t) for t in generated]

    # Format to sacrebleu
    ground_true_list = [[gt] for gt in ground_true]
    ground_true_sacre_bleu = list(zip(*ground_true_list))

    bleu = sacrebleu.corpus_bleu(
        generated,
        ground_true_sacre_bleu,
        tokenize="intl"  # Recommandé pour le français
    )

    # METEOR (reste par paire, ce n'est pas un modèle à charger, donc pas de coût de rechargement)
    meteor_scores = []
    for hyp, ref in zip(generated, ground_true_sacre_bleu[0]):
        tokenized_hyp = word_tokenize(hyp, language="french")
        tokenized_refs = [word_tokenize(ref, language="french")]
        meteor_scores.append(
            meteor_score(references=tokenized_refs, hypothesis=tokenized_hyp)
        )
    average_meteor = sum(meteor_scores) / len(meteor_scores)

    # BERTScore : un seul appel pour toute la liste
    refs = list(ground_true_sacre_bleu[0])
    _, _, f1 = bert_score(
        generated,
        refs,
        model_type=BERTSCORE_MODEL,
        num_layers=9,
    )
    average_bert_score = ((f1 - BERTSCORE_REFERENCE)/(1 - BERTSCORE_REFERENCE)).mean().item()

    return {
        "BERT_SCORE": average_bert_score,
        "BLEU": bleu.score / 100,
        "METEOR": average_meteor,
        "WER": wer(ground_true, generated)  # Distance de Levenshtein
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
    P, R, F1 = bert_score(
        ['Bonjour tout le monde'], 
        ["Comment aller vous ?"], 
        model_type="camembert-base",  # ou "flaubert/flaubert_base_cased"
        num_layers=12  # à ajuster selon le modèle
    )
    print(F1[0].item())