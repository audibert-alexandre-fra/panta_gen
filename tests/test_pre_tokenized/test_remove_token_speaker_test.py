from copy import deepcopy
import os
from pathlib import Path

from panta_gen import read_config
from panta_gen.data_processing.dataset import ParquetPantaDataset
from panta_gen.pre_tokenize import pre_tokenize
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_tokenize import CollateTrainingTokenize
from panta_gen.data_processing.dataset import PantaDataset, ParquetPantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.pre_tokenize.pre_tokenize import pre_tokenize
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import torch


def test_remove_token_speaker():
    task = AvailableTasks.TEXT2SPEECH
    batch_size = 4 # Dataset
    current_path = Path(__file__).resolve().parent # Path to data
    config = read_config(current_path / "config_test_tokenized.yaml") # Path to the config file
    json_path = "/home/getalp/audibeal/panta_genaratif/panta_gen/data_exemples/text_to_speech_tar.json" # Path to the tar
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4
    ) # Panta Processor
    dataset_name = "test" 
    if os.path.exists(dataset_name + ".parquet"):
        os.remove(dataset_name + ".parquet")
    
    pre_tokenize(
        task=AvailableTasks.TEXT2SPEECH,
        dataset_name=dataset_name,
        jsons_path=[json_path],
        processor=processor,
        device="cpu"
    )
    # Build Dataset to Compare
    dataset_parquet = ParquetPantaDataset(parquet_path=[dataset_name + ".parquet"], task=task)
    unified_dataset_parquet = UnifiedPantaDataset(datasets=[dataset_parquet])
    unified_dataset_copy = deepcopy(unified_dataset_parquet)

    # Build Collate
    collate_fn_parquet = CollateTrainingTokenize(processor=processor, sampling_speaker_token=0)
    collate_fn_parquet_remove = CollateTrainingTokenize(processor=processor, sampling_speaker_token=1)

    # Build Sampler
    sampler_parquet = GlobalTaskDistributedSampler(
        datasets=unified_dataset_parquet,
        batch_size=batch_size,
        rank=0, # rank should be 0 any way we will doing small evaluation
        world_size=1, # to process all the data
        shuffle=False,  # No shuffle to have consistent evaluation
        apply_upsampling=False # Should be false here
    )
    sampler_remove = GlobalTaskDistributedSampler(
        datasets=unified_dataset_copy,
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
    
    dataloader_remove = torch.utils.data.DataLoader(
        unified_dataset_copy,
        sampler=sampler_remove,
        batch_size=batch_size,
        collate_fn=collate_fn_parquet_remove,
        num_workers=0)

    for i, (data_parquet, data_remove) in enumerate(zip(dataloader_parquet, dataloader_remove)):
        for key in data_remove.keys():
            print(f' all keys: {list(data_remove.keys())}')
            if isinstance(data_parquet[key], torch.Tensor) and key in  ['input_ids', 'attention_mask', 'labels']:
                assert torch.all(data_parquet[key] == data_remove[key])
            elif isinstance(data_parquet[key], torch.Tensor):
                len_text = data_parquet['attention_mask'].shape[1] - 1 # Because of bos is not take into account
                print(data_parquet['attention_mask'].shape, data_parquet[key].shape)
                if not(torch.all(data_parquet[key][:, len_text + 36:] == data_remove[key][:, len_text + 2:])):
                    print(f'Parquet data: {data_parquet[key][:, len_text + 36:]}')
                    print(f'Remove data: {data_remove[key][:, len_text + 2:]}')
                if not(torch.all(data_parquet[key][:, :len_text + 2] == data_remove[key][:, :len_text + 2])):
                    print(data_parquet[key][:, :len_text + 10])
                    print("====")
                    print(data_remove[key][:, :len_text + 10])
                assert torch.all(data_parquet[key][:, len_text + 36:] == data_remove[key][:, len_text + 2:])
                assert torch.all(data_parquet[key][:, :len_text + 2] == data_remove[key][:, :len_text + 2])
            else:
                assert data_parquet[key] == data_remove[key]
    os.remove(dataset_name + ".parquet")


if __name__ == "__main__":
    test_remove_token_speaker()