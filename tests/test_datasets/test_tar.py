from pathlib import Path
import pytest
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset


json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_to_speech_tar.json"



def test_build_dataset_tar():
    """Fixture to load the Text_Speech_Dataset."""
    return PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT)


def test_iterate():
    """Fixture to load the Text_Speech_Dataset."""
    dataset = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.SPEECH2TEXT)
    assert len(dataset) == 10
    print(dataset[0])

if __name__ == '__main__':
    test_iterate()
