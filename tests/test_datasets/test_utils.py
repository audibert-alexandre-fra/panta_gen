import os
import pytest
import json
import tempfile
from pathlib import Path
import torch
import numpy as np
import soundfile as sf
from panta_gen.data_processing.utils import read_json, resolve_path, audio_preprocess

# Global test fixtures and paths
TEST_AUDIO_DIR = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "1.wav"
TEST_JSON_DIR = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"


@pytest.fixture
def temp_audio_file():
    """Create a temporary audio file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sample_rate = 16000
        duration = 2
        samples = np.random.randn(sample_rate * duration).astype(np.float32)
        sf.write(tmp.name, samples, sample_rate)
        yield tmp.name
        Path(tmp.name).unlink()


@pytest.fixture
def temp_json_file():
    """Create a temporary JSON file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix=".json", delete=False) as tmp:
        test_data = {"key": "value", "number": 42}
        json.dump(test_data, tmp)
        tmp.flush()
        yield tmp.name
        Path(tmp.name).unlink()


class TestReadJson:
    def test_read_valid_json(self, temp_json_file):
        """Test reading a valid JSON file."""
        result = read_json(temp_json_file)
        assert result == {"key": "value", "number": 42}

    def test_read_json_file_not_found(self):
        """Test reading a non-existent JSON file."""
        with pytest.raises(FileNotFoundError):
            read_json("nonexistent/path/file.json")

    def test_read_invalid_json(self):
        """Test reading invalid JSON content."""
        with tempfile.NamedTemporaryFile(mode='w', suffix=".json", delete=False) as tmp:
            tmp.write("{invalid json}")
            tmp.flush()
            with pytest.raises(json.JSONDecodeError):
                read_json(tmp.name)
            Path(tmp.name).unlink()


class TestResolvePath:
    def test_absolute_path(self):
        """Test with absolute path."""
        abs_path = Path("/tmp").absolute()
        result = resolve_path(str(abs_path), "/any/base")
        assert result == abs_path

    def test_relative_path(self, tmp_path):
        """Test with relative path."""
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        result = resolve_path("subdir", tmp_path)
        assert result == subdir

    def test_path_not_found(self, tmp_path):
        """Test when resolved path doesn't exist."""
        with pytest.raises(FileNotFoundError):
            resolve_path("nonexistent", tmp_path)

    def test_path_object_input(self, tmp_path):
        """Test with Path objects as input."""
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        result = resolve_path(Path("subdir"), Path(tmp_path))
        assert result == subdir


class TestAudioPreprocess:
    def test_basic_audio_preprocessing(self, temp_audio_file):
        """Test basic audio preprocessing."""
        result = audio_preprocess(temp_audio_file, sample_rate_expected=16000)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 1

    def test_audio_sample_rate_16k(self, temp_audio_file):
        """Test preprocessing with 16kHz sample rate."""
        result = audio_preprocess(temp_audio_file, sample_rate_expected=16000, max_seconds=3)
        assert result.shape[0] <= 16000 * 3

    def test_audio_sample_rate_8k(self):
        """Test preprocessing with 8kHz sample rate."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sample_rate = 8000
            duration = 2
            samples = np.random.randn(sample_rate * duration).astype(np.float32)
            sf.write(tmp.name, samples, sample_rate)
            
            result = audio_preprocess(tmp.name, sample_rate_expected=16000)
            assert isinstance(result, np.ndarray)
            Path(tmp.name).unlink()

    def test_audio_sample_rate_44_1k(self):
        """Test preprocessing with 44.1kHz sample rate."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sample_rate = 44100
            duration = 2
            samples = np.random.randn(sample_rate * duration).astype(np.float32)
            sf.write(tmp.name, samples, sample_rate)
            
            result = audio_preprocess(tmp.name, sample_rate_expected=16000)
            assert isinstance(result, np.ndarray)
            Path(tmp.name).unlink()

    def test_audio_max_duration_truncation(self, temp_audio_file):
        """Test audio truncation when exceeding max duration."""
        result = audio_preprocess(temp_audio_file, sample_rate_expected=16000, max_seconds=1)
        assert result.shape[0] <= 16000

    def test_audio_hop_length_padding(self, temp_audio_file):
        """Test audio padding with hop_length."""
        hop_length = 512
        result = audio_preprocess(
            temp_audio_file,
            sample_rate_expected=16000,
            hop_length=hop_length
        )
        assert result.shape[0] % hop_length == 0

    def test_audio_stereo_to_mono(self):
        """Test conversion from stereo to mono."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sample_rate = 16000
            duration = 1
            samples = np.random.randn(2, sample_rate * duration).astype(np.float32)
            sf.write(tmp.name, samples.T, sample_rate)
            
            result = audio_preprocess(tmp.name, sample_rate_expected=16000)
            assert result.ndim == 1
            Path(tmp.name).unlink()


    def test_audio_file_not_found(self):
        """Test preprocessing non-existent audio file."""
        with pytest.raises(Exception):
            audio_preprocess("/nonexistent/audio.wav")


def test_audio_from_mp3():
    audio_path = "/home/getalp/data/ASR_data/FR/CORPUS_AUDIO/COMMON_VOICE/cv-corpus-5-2020-06-22/fr/clips/common_voice_fr_20082099.mp3"
    audio_preprocess(audio_path)
    
if __name__ == "__main__":
    test_audio_from_mp3()