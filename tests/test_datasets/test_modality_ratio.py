from pathlib import Path

import pytest

from panta_gen.data_processing.base_dataset import AvailableTasks, Modalities
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data_exemples"


def _dataset(json_name: str, task: AvailableTasks, importance: int = 1) -> PantaDataset:
    return PantaDataset(jsons_path=[str(DATA_PATH / json_name)], task=task, importance=importance)


def test_modality_ratio_single_output_tasks():
    dataset = UnifiedPantaDataset(datasets=[
        _dataset("text_speech.json", AvailableTasks.TEXT2SPEECH, importance=1),
        _dataset("text_picto.json", AvailableTasks.TEXT2PICTO, importance=3),
    ])
    info = dataset.modality_ratio()
    assert info.inputs[Modalities.TEXT_INPUT] == pytest.approx(1.0)
    assert info.inputs[Modalities.PICTO_INPUT] == pytest.approx(0.0)
    assert info.outputs[Modalities.SPEECH_OUTPUT] == pytest.approx(0.25)
    assert info.outputs[Modalities.PICTO_OUTPUT] == pytest.approx(0.75)
    assert info.outputs[Modalities.TEXT_OUTPUT] == pytest.approx(0.0)


def test_modality_ratio_combo_tasks():
    dataset = UnifiedPantaDataset(datasets=[
        _dataset("picto_to_text_picto_speech.json", AvailableTasks.PICTO2TEXTPICTOSPEECH),
        _dataset("text_to_text_picto_speech.json", AvailableTasks.TEXT2TEXTPICTOSPEECH),
        _dataset("text_picto.json", AvailableTasks.PICTO2TEXT, importance=2),
    ])
    info = dataset.modality_ratio()
    assert info.inputs[Modalities.PICTO_INPUT] == pytest.approx(0.75)
    assert info.inputs[Modalities.TEXT_INPUT] == pytest.approx(0.25)
    assert info.outputs[Modalities.TEXT_OUTPUT] == pytest.approx(1.0)
    assert info.outputs[Modalities.PICTO_OUTPUT] == pytest.approx(0.5)
    assert info.outputs[Modalities.SPEECH_OUTPUT] == pytest.approx(0.5)


def test_modality_ratio_speech_input():
    # Speech is used both as an input (speech2text) and as an output (text2speech, combo tasks)
    dataset = UnifiedPantaDataset(datasets=[
        _dataset("text_speech.json", AvailableTasks.SPEECH2TEXT),
        _dataset("text_speech.json", AvailableTasks.TEXT2SPEECH),
        _dataset("text_to_text_picto_speech.json", AvailableTasks.TEXT2TEXTPICTOSPEECH, importance=2),
    ])
    info = dataset.modality_ratio()
    assert info.inputs[Modalities.SPEECH_INPUT] == pytest.approx(0.25)
    assert info.inputs[Modalities.TEXT_INPUT] == pytest.approx(0.75)
    assert info.outputs[Modalities.SPEECH_OUTPUT] == pytest.approx(0.75)
    assert info.outputs[Modalities.TEXT_OUTPUT] == pytest.approx(0.75)
    assert info.outputs[Modalities.PICTO_OUTPUT] == pytest.approx(0.5)


def test_modality_ratio_speech_combo_task():
    dataset = UnifiedPantaDataset(datasets=[
        _dataset("speech_to_text_picto_speech.json", AvailableTasks.SPEECH2TEXTPICTOSPEECH),
        _dataset("picto_to_text_picto_speech.json", AvailableTasks.PICTO2TEXTPICTOSPEECH),
    ])
    info = dataset.modality_ratio()
    assert info.inputs[Modalities.SPEECH_INPUT] == pytest.approx(0.5)
    assert info.inputs[Modalities.PICTO_INPUT] == pytest.approx(0.5)
    assert info.outputs[Modalities.TEXT_OUTPUT] == pytest.approx(1.0)
    assert info.outputs[Modalities.PICTO_OUTPUT] == pytest.approx(1.0)
    assert info.outputs[Modalities.SPEECH_OUTPUT] == pytest.approx(1.0)
