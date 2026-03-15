from pathlib import Path

import pytest
import torch

from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import ParquetPantaDataset



# Test BasePantaDataset
class TestBasePantaDataset:
    """Tests for the BasePantaDataset abstract base class."""

    def test_base_panta_dataset_cannot_be_instantiated(self):
        """Test that BasePantaDataset is abstract and cannot be instantiated."""
        with pytest.raises(TypeError):
            ParquetPantaDataset()

    def test_base_panta_dataset_requires_tasks_property(self):
        """Test that subclasses must implement the tasks property."""

        class IncompleteDataset(ParquetPantaDataset):
            pass

        with pytest.raises(TypeError):
            IncompleteDataset()




def test_no_shuffling_in_base_dataset():
    """Test that BasePantaDataset does not shuffle data."""
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "test.parquet"
    dataset_1 = ParquetPantaDataset(
        parquet_path=[str(path_to_paquet)],
        task=AvailableTasks.TEXT2PICTO,
    )

    dataset_2 = ParquetPantaDataset(
        parquet_path=[str(path_to_paquet)],
        task=AvailableTasks.TEXT2PICTO,
    )
    for i in range(len(dataset_1)):
        for key in dataset_1[i].keys():
            assert torch.all(dataset_1[i][key] == dataset_2[i][key])



def exactract_sub_dataset():
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "test.parquet"
    dataset_1 = ParquetPantaDataset(
        parquet_path=[str(path_to_paquet)],
        task=AvailableTasks.TEXT2PICTO,
    )

    original_size = len(dataset_1)
    val = dataset_1.split_dataset(10)
    assert len(val) == 10
    assert len(dataset_1) == original_size - 10


if __name__ == "__main__":
    exactract_sub_dataset()
