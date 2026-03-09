from pathlib import Path

from nltk import data
import torch

from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_tokenize import CollateTrainingTokenize
from panta_gen.data_processing.dataset import ParquetPantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


def test_build_dataset_pretokenzie():
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "test.parquet"
    dataset = ParquetPantaDataset(parquet_path=path_to_paquet,  task=AvailableTasks.TEXT2PICTO)
    assert isinstance(len(dataset), int)
    assert len(dataset) == 10
    print(dataset[0])


def test_build_collate_TEXT2SPEECH_TOKENIZE():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "text2speech.parquet"
    dataset = ParquetPantaDataset(parquet_path=path_to_paquet,  task=AvailableTasks.TEXT2SPEECH)
    unified_dataset = UnifiedPantaDataset(datasets=[dataset])
    batch_size = 2
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    sampler =  GlobalTaskDistributedSampler(
        datasets=unified_dataset,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    collate_fn = CollateTrainingTokenize(processor=processor)
    dataloader = torch.utils.data.DataLoader(
        unified_dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=4,
    )
    for data in dataloader:
        print(data)


def test_build_collate_TEXT2PICTO_TOKENIZE():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "text2picto.parquet"
    dataset = ParquetPantaDataset(parquet_path=path_to_paquet,  task=AvailableTasks.TEXT2PICTO)
    unified_dataset = UnifiedPantaDataset(datasets=[dataset])
    batch_size = 2
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    sampler =  GlobalTaskDistributedSampler(
        datasets=unified_dataset,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    collate_fn = CollateTrainingTokenize(processor=processor)
    dataloader = torch.utils.data.DataLoader(
        unified_dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=4,
    )
    for data in dataloader:
        print(data)


def test_build_collate_SPEECH2PTEXT_TOKENIZE():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "speech2text.parquet"
    dataset = ParquetPantaDataset(parquet_path=path_to_paquet,  task=AvailableTasks.SPEECH2TEXT)
    unified_dataset = UnifiedPantaDataset(datasets=[dataset])
    batch_size = 2
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    sampler =  GlobalTaskDistributedSampler(
        datasets=unified_dataset,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    collate_fn = CollateTrainingTokenize(processor=processor)
    dataloader = torch.utils.data.DataLoader(
        unified_dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=4,
    )
    for data in dataloader:
        print(data)


def test_build_collate_Picto2Text():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    current_path = Path(__file__).resolve().parent.parent.parent
    path_to_paquet = current_path / "data_exemples" / "picto2text.parquet"
    dataset = ParquetPantaDataset(parquet_path=path_to_paquet,  task=AvailableTasks.PICTO2TEXT)
    unified_dataset = UnifiedPantaDataset(datasets=[dataset])
    batch_size = 2
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    )
    sampler =  GlobalTaskDistributedSampler(
        datasets=unified_dataset,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    collate_fn = CollateTrainingTokenize(processor=processor)
    dataloader = torch.utils.data.DataLoader(
        unified_dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_fn, # Use panta collate here,
        num_workers=4,
    )
    for data in dataloader:
        print(data)



if __name__ == '__main__':
    test_build_collate_Picto2Text()