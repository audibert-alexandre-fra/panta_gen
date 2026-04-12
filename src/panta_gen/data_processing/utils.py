""" Utils fonction mainly to deal with audio data"""
import json
import math
import random
import tarfile
from typing import Any
from pathlib import Path
from torch import Tensor
from mistral_common.audio import Audio
import numpy as np
import torch
import soundfile as sf
from torchvision import io


def read_json(path: str) -> dict[str, Any]:
    """
    Read a JSON file and return its content.
    
    Args:
        path: Path to the JSON file
        
    Returns:
        Content of the JSON file
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(path: str, data: dict[str, Any]):
    if not(path.endswith(".json")):
        path += ".json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )

def resolve_path(path1: str | Path, path2: str | Path, **kwargs) -> Path:
    """
    Resolve a path relative to a base path.
    
    If path1 is absolute, returns path1 as a Path object.
    Otherwise, returns path2 joined with path1.
    
    Args:
        path1: The primary path (string or Path object)
        path2: The base path for relative resolution (string or Path object)
        
    Returns:
        Resolved absolute path as a Path object
        
    Raises:
        TypeError: If path1 or path2 is not a string or Path object
        FileNotFoundError: If the resolved path does not exist
    """
    try:
        p1 = Path(path1)
        p2 = Path(path2)
    except (TypeError, ValueError) as e:
        raise TypeError(f"Invalid path type: {e}")
    
    if p1.is_absolute():
        resolved = p1
    else:
        resolved = p2 / p1
    
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset not found: {resolved}")
    
    return resolved

_TAR_CACHE = {}

def get_tar(tar_path):
    """
    Retourne un tuple (tarfile_obj, members_index)
    - tarfile_obj : l'objet TarFile ouvert
    - members_index : dict {filename: TarInfo} pour lookup rapide
    """
    if tar_path not in _TAR_CACHE:
        tar = tarfile.open(tar_path, "r")
        # créer un index des fichiers du tar
        members_index = {m.name: m for m in tar.getmembers()}
        _TAR_CACHE[tar_path] = (tar, members_index)
    return _TAR_CACHE[tar_path]

def extract_file_from_tar(tar_path, filename):
    """
    Extrait rapidement un fichier depuis un tar grâce à l'index
    """
    tar, index = get_tar(tar_path)
    tarinfo = index.get(filename)
    if tarinfo is None:
        raise FileNotFoundError(f"{filename} not found in {tar_path}")
    return tar.extractfile(tarinfo)


def audio_preprocess(
    audio_path: str,
    sample_rate_expected: int = 16_000,
    hop_length: int | None = None,
    max_seconds: int = -1,
    tar_path: str | None = None,
) -> Tensor:
    """
    Load an audio file, resample if necessary, and return a normalized 1D PyTorch tensor (mono).
    
    Args:
        audio_path: Path to the audio file
        sample_rate_expected: Target sample rate in Hz (default: 16000)
        hop_length: Optional hop length for padding alignment
        max_seconds: Maximum duration in seconds (default: 3)
        
    Returns:
        Normalized audio waveform as a 1D PyTorch tensor
    """
    if tar_path is not None:
        f = extract_file_from_tar(tar_path, audio_path)
        if f is None:
            raise FileNotFoundError(f"{audio_path} not found in {tar_path}")
        audio_bytes = f.read()
        waveform = Audio.from_bytes(audio_bytes)
    else:
        waveform = Audio.from_file(audio_path, strict=False)
    
    if waveform.sampling_rate != sample_rate_expected:
        waveform.resample(sample_rate_expected)
    
    waveform = waveform.audio_array
    # Truncate if exceeds max duration
    if max_seconds > 0:
        max_length = int(max_seconds * sample_rate_expected)
        if waveform.shape[-1] > max_length:
            start_pos = random.randint(0, waveform.shape[-1] - max_length - 1)
            waveform = waveform[..., start_pos:start_pos + max_length]
    
    # Pad if hop_length is specified
    if hop_length is not None:
        length = waveform.shape[-1]
        left_pad = math.ceil(length / hop_length) * hop_length - length
        if left_pad > 0:
            # waveform : np.array de forme (N,)
            waveform = np.pad(waveform, (left_pad, 0), mode='constant', constant_values=0)
    return waveform.squeeze()


def save_signal_to_wav(
        signal: Tensor | np.ndarray,
        filename: str,
        signaling_rate: int=16_000,
        expected_sampling_rate: int=16_000
    ) -> None:
    """ Function to save audio

    Args:
        signal (Tensor | np.ndarray): 
        filename (str): name to save the audio
        signaling_rate (int, optional): Initiale sampling rate. Defaults to 16_000.
        expected_sampling_rate (int, optional): Target sampling rate. Defaults to 16_000.
    """
    if isinstance(signal, torch.Tensor):
        signal = signal.detach().cpu().numpy().flatten()
    
    signal = Audio(audio_array=signal, sampling_rate=signaling_rate, format="wav")

    if signaling_rate != expected_sampling_rate:
        signal.resample(expected_sampling_rate)
    
    signal = signal.audio_array
    
    sf.write(filename, signal, expected_sampling_rate)


def audio_meta_data(
    audio_path: str,
    tar_path: str | None = None,
) -> Tensor:
    if tar_path is not None:
        f = extract_file_from_tar(tar_path, audio_path)
        if f is None:
            raise FileNotFoundError(f"{audio_path} not found in {tar_path}")
        audio_bytes = f.read()
        waveform = Audio.from_bytes(audio_bytes)
    else:
        waveform = Audio.from_file(audio_path, strict=False)
    meta_data = {
        "sampling_rate": waveform.sampling_rate,
        "duration": waveform.duration,
    }
    return meta_data



import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# à exécuter une seule fois
nltk.download('punkt')
nltk.download('stopwords')

def nettoyer_texte(texte, langue="french"):
    # Tokenisation
    tokens = word_tokenize(texte, language=langue)
    
    # Stop words
    stop_words = set(stopwords.words(langue))
    
    # Nettoyage
    mots_propres = [
        mot.lower()
        for mot in tokens
        if mot.lower() not in stop_words
        and mot not in string.punctuation
    ]
    
    return mots_propres