from pathlib import Path
import pytest
from panta_gen.data_processing.dataset import Text_Speech_Dataset
from panta_gen.data_processing.base_dataset import AvailableTasks


json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"



@pytest.fixture
def dataset():
    """Fixture to load the Text_Speech_Dataset."""
    return Text_Speech_Dataset(str(json_path))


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
    assert "text" in sample
    assert "speech_path" in sample
    assert isinstance(sample["text"], str)
    assert isinstance(sample["speech_path"], (str, Path))


def test_dataset_getitem_all_indices(dataset):
    """Test that all indices are accessible."""
    for i in range(len(dataset)):
        sample = dataset[i]
        assert sample is not None


def test_dataset_getitem_out_of_bounds(dataset):
    """Test that accessing out of bounds raises IndexError."""
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_available_tasks(dataset):
    """Test that available tasks are correct."""
    tasks = dataset.available_tasks
    assert isinstance(tasks, list)
    assert AvailableTasks.SPEECH2TEXT in tasks
    assert AvailableTasks.TEXT2SPEECH in tasks
