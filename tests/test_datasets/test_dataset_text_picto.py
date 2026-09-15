from pathlib import Path
import pytest
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.data_processing.base_dataset import AvailableTasks


json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"


@pytest.fixture
def dataset():
    """Fixture to load the Text_Speech_Dataset."""
    return PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)


def test_dataset_initialization(dataset):
    """Test that dataset initializes correctly."""
    assert dataset is not None
    assert dataset.dataset is not None


def test_dataset_length(dataset):
    """Test that dataset length is correct."""
    assert len(dataset) > 0
    assert isinstance(len(dataset), int)


def test_dataset_getitem(dataset):
    """Test that __getitem__ returns correct structure."""
    sample = dataset[0]
    assert isinstance(sample, dict)
    assert "text_input" in sample
    assert "pictos_path_output" in sample


def test_dataset_getitem_types(dataset):
    """Test that __getitem__ returns correct data types."""
    sample = dataset[0]
    assert isinstance(sample["text_input"], str)
    assert isinstance(sample["pictos_path_output"], list)


def test_dataset_available_tasks(dataset):
    """Test that available tasks are correct."""
    tasks = dataset.tasks
    assert isinstance(tasks, AvailableTasks)
    assert AvailableTasks.TEXT2PICTO == tasks


def test_dataset_index_out_of_bounds(dataset):
    """Test that accessing invalid index raises IndexError."""
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_dataset_negative_index(dataset):
    """Test that negative indexing works."""
    sample = dataset[-1]
    assert "text_input" in sample
    assert "pictos_path_output" in sample