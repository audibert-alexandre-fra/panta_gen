from pathlib import Path
import pytest
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset


json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"



@pytest.fixture
def dataset():
    """Fixture to load the Text_Speech_Dataset."""
    return PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2SPEECH)


def test_dataset_initialization(dataset):
    """Test that the dataset initializes correctly."""
    assert dataset is not None
    assert dataset.dataset is not None


def test_dataset_length(dataset):
    """Test that the dataset length is correct."""
    assert len(dataset) > 0
    assert isinstance(len(dataset), int)


def test_dataset_getitem(dataset):
    """Test that retrieving an item returns correct structure."""
    sample = dataset[0]
    assert isinstance(sample, dict)
    assert "text_input" in sample
    assert "speech_path_output" in sample
    assert isinstance(sample["text_input"], str)
    assert isinstance(sample["speech_path_output"], (str, Path))


def test_dataset_getitem_all_indices(dataset):
    """Test that all indices are accessible."""
    for i in range(len(dataset)):
        sample = dataset[i]
        assert sample is not None


def test_dataset_getitem_out_of_bounds(dataset):
    """Test that accessing out of bounds raises IndexError."""
    with pytest.raises(IndexError):
        dataset[len(dataset)]



### test tar
