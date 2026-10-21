from pathlib import Path
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
import pytest
from enum import Enum

from panta_gen.data_processing.base_dataset import (
    Modalities,
    Tasks,
    AvailableTasks,
    TaskName,
    BasePantaDataset,
    identity_function,
)


# Test utility functions
class TestIdentityFunction:
    """Tests for the identity_function utility."""

    def test_identity_function_returns_input_unchanged(self):
        """Test that identity_function returns the exact input without modification."""
        assert identity_function(42) == 42
        assert identity_function("test") == "test"
        assert identity_function([1, 2, 3]) == [1, 2, 3]

    def test_identity_function_with_none(self):
        """Test that identity_function handles None input correctly."""
        assert identity_function(None) is None


# Test Modalities Enum
class TestModalities:
    """Tests for the Modalities enum."""

    def test_modalities_enum_has_required_members(self):
        """Test that Modalities enum contains all expected modalities."""
        assert hasattr(Modalities, "SPEECH_INPUT")
        assert hasattr(Modalities, "SPEECH_OUTPUT")
        assert hasattr(Modalities, "TEXT_INPUT")
        assert hasattr(Modalities, "TEXT_OUTPUT")
        assert hasattr(Modalities, "PICTO_INPUT")
        assert hasattr(Modalities, "PICTO_OUTPUT")

    def test_modalities_speech_input_contains_speech_path(self):
        """Test that SPEECH_INPUT modality has speech_path_input processor."""
        assert "speech_path_input" in Modalities.SPEECH_INPUT.value

    def test_modalities_speech_output_contains_speech_path(self):
        """Test that SPEECH_OUTPUT modality has speech_path_output processor."""
        assert "speech_path_output" in Modalities.SPEECH_OUTPUT.value

    def test_modalities_text_input_contains_text_processor(self):
        """Test that TEXT_INPUT modality has text_input processor using identity function."""
        assert "text_input" in Modalities.TEXT_INPUT.value
        assert Modalities.TEXT_INPUT.value.process == identity_function

    def test_modalities_text_output_contains_text_processor(self):
        """Test that TEXT_OUTPUT modality has text_output processor using identity function."""
        assert "text_output" in Modalities.TEXT_OUTPUT.value
        assert Modalities.TEXT_OUTPUT.value.process == identity_function

    def test_modalities_picto_input_contains_pictos_path(self):
        """Test that PICTO_INPUT modality has pictos_path_input processor."""
        assert "pictos_path_input" in Modalities.PICTO_INPUT.value

    def test_modalities_picto_output_contains_pictos_path(self):
        """Test that PICTO_OUTPUT modality has pictos_path_output processor."""
        assert "pictos_path_output" in Modalities.PICTO_OUTPUT.value


# Test Tasks dataclass
class TestTasks:
    """Tests for the Tasks dataclass."""

    def test_tasks_dataclass_is_frozen(self):
        """Test that Tasks instances are immutable."""
        task = Tasks(
            name="text2speech",
            inputs=(Modalities.TEXT_INPUT,),
            outputs=(Modalities.SPEECH_OUTPUT,),
        )
        with pytest.raises(AttributeError):
            task.name = "speech2text"

    def test_tasks_creation_with_custom_collate(self):
        """Test that Tasks can be created with a custom collate function."""
        custom_collate = lambda x: x
        task = Tasks(
            name="text2speech",
            inputs=(Modalities.TEXT_INPUT,),
            outputs=(Modalities.SPEECH_OUTPUT,),
            collate=custom_collate,
        )
        assert task.collate == custom_collate


# Test AvailableTasks Enum
class TestAvailableTasks:
    """Tests for the AvailableTasks enum."""

    def test_available_tasks_has_all_task_types(self):
        """Test that all expected task types are defined."""
        assert hasattr(AvailableTasks, "TEXT2SPEECH")
        assert hasattr(AvailableTasks, "SPEECH2TEXT")
        assert hasattr(AvailableTasks, "TEXT2PICTO")
        assert hasattr(AvailableTasks, "PICTO2TEXT")
        assert hasattr(AvailableTasks, "PICTO2TEXTPICTOSPEECH")
        assert hasattr(AvailableTasks, "TEXT2TEXTPICTOSPEECH")
        assert hasattr(AvailableTasks, "SPEECH2TEXTPICTOSPEECH")

    def test_text2speech_task_configuration(self):
        """Test TEXT2SPEECH task has correct inputs and outputs."""
        task = AvailableTasks.TEXT2SPEECH.value
        assert task.name == "text2speech"
        assert task.inputs == (Modalities.TEXT_INPUT,)
        assert task.outputs == (Modalities.SPEECH_OUTPUT,)

    def test_speech2text_task_configuration(self):
        """Test SPEECH2TEXT task has correct inputs and outputs."""
        task = AvailableTasks.SPEECH2TEXT.value
        assert task.name == "speech2text"
        assert task.inputs == (Modalities.SPEECH_INPUT,)
        assert task.outputs == (Modalities.TEXT_OUTPUT,)

    def test_speech2textpictospeech_task_configuration(self):
        """Test SPEECH2TEXTPICTOSPEECH task: speech question in, answer in text, pictos and speech"""
        task = AvailableTasks.SPEECH2TEXTPICTOSPEECH.value
        assert task.name == "speech2textpictospeech"
        assert task.inputs == (Modalities.SPEECH_INPUT,)
        assert task.outputs == (Modalities.TEXT_OUTPUT, Modalities.PICTO_OUTPUT, Modalities.SPEECH_OUTPUT)

    def test_text2picto_task_configuration(self):
        """Test TEXT2PICTO task has correct inputs and outputs."""
        task = AvailableTasks.TEXT2PICTO.value
        assert task.name == "text2picto"
        assert task.inputs == (Modalities.TEXT_INPUT,)
        assert task.outputs == (Modalities.PICTO_OUTPUT,)

    def test_picto2text_task_configuration(self):
        """Test PICTO2TEXT task has correct inputs and outputs."""
        task = AvailableTasks.PICTO2TEXT.value
        assert task.name == "picto2text"
        assert task.inputs == (Modalities.PICTO_INPUT,)
        assert task.outputs == (Modalities.TEXT_OUTPUT,)


# Test BasePantaDataset
class TestBasePantaDataset:
    """Tests for the BasePantaDataset abstract base class."""

    def test_base_panta_dataset_cannot_be_instantiated(self):
        """Test that BasePantaDataset is abstract and cannot be instantiated."""
        with pytest.raises(TypeError):
            BasePantaDataset()

    def test_base_panta_dataset_requires_tasks_property(self):
        """Test that subclasses must implement the tasks property."""

        class IncompleteDataset(BasePantaDataset):
            pass

        with pytest.raises(TypeError):
            IncompleteDataset()

    def test_base_panta_dataset_with_tasks_implementation(self):
        """Test that a concrete implementation with tasks property can be instantiated."""

        class ConcreteDataset(BasePantaDataset):
            @property
            def tasks(self) -> AvailableTasks:
                return AvailableTasks.TEXT2SPEECH

            def __len__(self):
                return 0

            def __getitem__(self, idx):
                pass

        dataset = ConcreteDataset()
        assert dataset.tasks == AvailableTasks.TEXT2SPEECH


def test_no_shuffling_in_base_dataset():
    """Test that BasePantaDataset does not shuffle data."""
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    dataset_1 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )

    dataset_2 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )

    assert dataset_1.dataset == dataset_2.dataset


def exactract_sub_dataset():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    dataset_1 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    original_size = len(dataset_1)
    val = dataset_1.split_dataset(0.2)
    assert len(val) == original_size * 0.2
    assert len(dataset_1) == original_size * 0.8


def no_shuffling_in_sub_dataset():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    dataset_1 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )

    dataset_2 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    sub_1 = dataset_1.split_dataset(0.2)
    sub_2 = dataset_2.split_dataset(0.2)

    assert sub_1.dataset == sub_2.dataset


def test_up_sampling():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    def build_panta_dataset(size_1, size_2, importance_1, importance_2):
        dataset_1 = PantaDataset(
            jsons_path=[str(json_path)] * size_1,
            task=AvailableTasks.TEXT2SPEECH,
            importance=importance_1,
        )
        dataset_2 = PantaDataset(
            jsons_path=[str(json_path)] * size_2,
            task=AvailableTasks.TEXT2SPEECH,
            importance=importance_2,
        )
        dataset = UnifiedPantaDataset([dataset_1, dataset_2])
        return dataset.compute_dataset_upsampling()

    assert all(build_panta_dataset(10, 10, 1, 1) == [1, 1]), f'{build_panta_dataset(10, 10, 1, 1)} != [1, 1]'
    assert all(build_panta_dataset(10, 10, 2, 1) == [2, 1]), f'{build_panta_dataset(10, 10, 2, 1)} != [2, 1]'
    assert all(build_panta_dataset(10, 10, 1, 2) == [1, 2]), f'{build_panta_dataset(10, 10, 1, 2)} != [1, 2]'
    assert all(build_panta_dataset(5, 10, 1, 1) == [2, 1]), f'{build_panta_dataset(5, 10, 1, 1)} != [2, 1]'
    assert all(build_panta_dataset(10, 5, 1, 1) == [1, 2]), f'{build_panta_dataset(10, 5, 1, 1)} != [1, 2]'


def test_split():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    dataset_1 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    original_size = len(dataset_1)
    p = dataset_1.split_dataset(2)
    assert len(p) == 2
    assert len(dataset_1) == original_size - 2


def test_not_empty():
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "train_test.json"
    )
    dataset_1 = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2SPEECH,
    )
    assert len(dataset_1) != 0

if __name__ == "__main__":
    test_not_empty()

