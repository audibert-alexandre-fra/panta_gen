from pathlib import Path
import pytest
from panta_gen.data_processing.dataset import Text_Picto_Dataset
from panta_gen.data_processing.base_dataset import AvailableTasks


json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"


@pytest.fixture
def dataset():
    """Fixture to load the Text_Picto_Dataset."""
    return Text_Picto_Dataset(str(json_path))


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
    assert "text" in sample
    assert "pictos_path" in sample


def test_dataset_getitem_types(dataset):
    """Test that __getitem__ returns correct data types."""
    sample = dataset[0]
    assert isinstance(sample["text"], str)
    assert isinstance(sample["pictos_path"], list)


def test_dataset_available_tasks(dataset):
    """Test that available tasks are correct."""
    tasks = dataset.available_tasks
    assert isinstance(tasks, list)
    assert AvailableTasks.TEXT2PICTO in tasks
    assert AvailableTasks.PICTO2TEXT in tasks


def test_dataset_index_out_of_bounds(dataset):
    """Test that accessing invalid index raises IndexError."""
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_dataset_negative_index(dataset):
    """Test that negative indexing works."""
    sample = dataset[-1]
    assert "text" in sample
    assert "pictos_path" in sample