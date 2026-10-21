import os
from pathlib import Path

from jiwer import process
from nltk import data
import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate, GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_tokenize import CollateTrainingTokenize
from panta_gen.data_processing.collate_tokenize_instruct import CollateTrainingTokenizeInstruct
from panta_gen.data_processing.dataset import PantaDataset, ParquetPantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.pre_tokenize.pre_tokenize import pre_tokenize
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import pytest

@pytest.mark.parametrize(
    "task",
    [
        AvailableTasks.PICTO2TEXT,
        AvailableTasks.SPEECH2TEXT,
        AvailableTasks.TEXT2SPEECH,
        AvailableTasks.TEXT2PICTO,
    ],
)
def test_build_compare_pre_tokenize(task: AvailableTasks):
    batch_size = 4
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path / "config_test_tokenized.yaml")
    json_path = "/home/getalp/audibeal/panta_genaratif/panta_gen/datasets/train_test_short.json"
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    dataset_name = "test"
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")
    
    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=[json_path],
        processor=processor,
        device="cpu",
        instruct=True
    )
    # Build Dataset to Compare
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])


    dataset_standard = PantaDataset(jsons_path=[json_path], task=task)
    unified_dataset_standard = UnifiedPantaDataset(datasets=[dataset_standard])

    # Build Collate
    collate_fn_parquet = CollateTrainingTokenizeInstruct(processor=processor, sampling_speaker_token=0)
    collate_fn_standard = GroupedPantaCollateInstruct(processor=processor)

    # Build Sampler
    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    sampler_standard = GlobalTaskDistributedSampler(
        datasets=unified_dataset_standard,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )

    # Build Dataloader
    dataloader_parquet = torch.utils.data.DataLoader(
        unified_dataset_parquet,
        sampler=sampler_parquet,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet,
        num_workers=0)
    
    dataloader_standard = torch.utils.data.DataLoader(
        unified_dataset_standard,
        sampler=sampler_standard,
        batch_size=batch_size,
        collate_fn=collate_fn_standard,
        num_workers=0)

    for i, (data_parquet, data_standard) in enumerate(zip(dataloader_parquet, dataloader_standard)):
        for key in data_standard.keys():
            if isinstance(data_parquet[key], torch.Tensor):
                assert torch.all(data_parquet[key] == data_standard[key])
            else:
                assert data_parquet[key] == data_standard[key]
        break
    os.remove(dataset_name + ".parquet")


@pytest.mark.parametrize(
    "task, json_name",
    [
        (AvailableTasks.PICTO2TEXTPICTOSPEECH, "picto_to_text_picto_speech.json"),
        (AvailableTasks.TEXT2TEXTPICTOSPEECH, "text_to_text_picto_speech.json"),
        (AvailableTasks.SPEECH2TEXTPICTOSPEECH, "speech_to_text_picto_speech.json"),
    ],
)
def test_build_compare_pre_tokenize_combo_tasks(task: AvailableTasks, json_name: str):
    """ The pre-tokenized (parquet) path and the standard on-the-fly path must produce
    identical batches for the combo tasks: there is no randomness left in the collates
    (sampling_speaker_token=0), so the ids / labels must be an exact match (the speech
    input features only differ by float rounding, see below). """
    batch_size = 4
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path / "config_test_tokenized.yaml")
    json_path = str(Path(__file__).resolve().parent.parent.parent / "data_exemples" / json_name)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    dataset_name = "test"
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")

    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=[json_path],
        processor=processor,
        device="cpu",
        instruct=True
    )
    # Build Dataset to Compare
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])

    dataset_standard = PantaDataset(jsons_path=[json_path], task=task)
    unified_dataset_standard = UnifiedPantaDataset(datasets=[dataset_standard])

    # Build Collate
    collate_fn_parquet = CollateTrainingTokenizeInstruct(processor=processor, sampling_speaker_token=0)
    collate_fn_standard = GroupedPantaCollateInstruct(processor=processor)

    # Build Sampler
    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    sampler_standard = GlobalTaskDistributedSampler(
        datasets=unified_dataset_standard,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )

    # Build Dataloader
    dataloader_parquet = torch.utils.data.DataLoader(
        unified_dataset_parquet,
        sampler=sampler_parquet,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet,
        num_workers=0)

    dataloader_standard = torch.utils.data.DataLoader(
        unified_dataset_standard,
        sampler=sampler_standard,
        batch_size=batch_size,
        collate_fn=collate_fn_standard,
        num_workers=0)

    for i, (data_parquet, data_standard) in enumerate(zip(dataloader_parquet, dataloader_standard)):
        assert sorted(data_parquet.keys()) == sorted(data_standard.keys())
        for key in data_standard.keys():
            if isinstance(data_parquet[key], torch.Tensor):
                assert data_parquet[key].shape == data_standard[key].shape, f"{key}: shape mismatch {data_parquet[key].shape} != {data_standard[key].shape}"
                if data_standard[key].is_floating_point():
                    # Speech features: computed per sample (standard) or in batch (pre-tokenized), float rounding only
                    assert torch.max(torch.abs(data_parquet[key] - data_standard[key])) < 1e-6, f"{key}: values differ between the pre-tokenized and the standard path"
                else:
                    assert torch.all(data_parquet[key] == data_standard[key]), f"{key}: values differ between the pre-tokenized and the standard path"
            else:
                assert data_parquet[key] == data_standard[key], f"{key}: values differ between the pre-tokenized and the standard path"
        break
    os.remove(dataset_name + ".parquet")


@pytest.mark.parametrize(
    "task",
    [
        AvailableTasks.SPEECH2TEXT,
        AvailableTasks.TEXT2SPEECH,
    ],
)
def test_build_compare_pre_tokenize_tar(task: AvailableTasks):
    batch_size = 4
    current_path = Path(__file__).resolve().parent
    config = read_config(current_path / "config_test_tokenized.yaml")
    json_path = "/home/getalp/audibeal/panta_genaratif/panta_gen/data_exemples/text_to_speech_tar.json"
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    dataset_name = "test"
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")
    
    pre_tokenize(
        task=task,
        dataset_name=dataset_name,
        jsons_path=[json_path],
        processor=processor,
        device="cpu",
        instruct=True
    )
    # Build Dataset to Compare
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])


    dataset_standard = PantaDataset(jsons_path=[json_path], task=task)
    unified_dataset_standard = UnifiedPantaDataset(datasets=[dataset_standard])

    # Build Collate
    collate_fn_parquet = CollateTrainingTokenizeInstruct(processor=processor, sampling_speaker_token=0)
    collate_fn_standard = GroupedPantaCollateInstruct(processor=processor)

    # Build Sampler
    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    sampler_standard = GlobalTaskDistributedSampler(
        datasets=unified_dataset_standard,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )

    # Build Dataloader
    dataloader_parquet = torch.utils.data.DataLoader(
        unified_dataset_parquet,
        sampler=sampler_parquet,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet,
        num_workers=0)
    
    dataloader_standard = torch.utils.data.DataLoader(
        unified_dataset_standard,
        sampler=sampler_standard,
        batch_size=batch_size,
        collate_fn=collate_fn_standard,
        num_workers=0)

    for i, (data_parquet, data_standard) in enumerate(zip(dataloader_parquet, dataloader_standard)):
        for key in data_standard.keys():
            if isinstance(data_parquet[key], torch.Tensor):
                assert torch.max(torch.abs(data_parquet[key] - data_standard[key]))< 1e-6
            else:
                assert data_parquet[key] == data_standard[key]
    os.remove(dataset_name + ".parquet")



if __name__ == '__main__':
    test_build_compare_pre_tokenize_tar(AvailableTasks.TEXT2SPEECH)