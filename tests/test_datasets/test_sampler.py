

from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer

json_path_text_speech = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
json_path_text_picto = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"

def test_build_dataloader():
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path_text_speech)], task=AvailableTasks.TEXT2SPEECH),
                                    PantaDataset(jsons_path=[str(json_path_text_picto)], task=AvailableTasks.TEXT2PICTO)
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)

    for batch in dataloader:
        print(batch)


def test_build_dataloader_multi_gpu_test():
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path_text_speech)], task=AvailableTasks.TEXT2SPEECH),
                                    PantaDataset(jsons_path=[str(json_path_text_picto)], task=AvailableTasks.TEXT2PICTO)
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=1, world_size=2)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)

    for batch in dataloader:
        print(batch)
        assert batch["input_ids"].shape[0] == batch_size


def test_len():
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path_text_speech)], task=AvailableTasks.TEXT2SPEECH),
                                    PantaDataset(jsons_path=[str(json_path_text_picto)], task=AvailableTasks.TEXT2PICTO)
                                ]
                            )
    for batch_size in [1, 2, 3, 4, 5]: 
        sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=batch_size, rank=0, world_size=1)
        assert len(sampler) % batch_size == 0, "The length of the dataset should be divisible by the batch size."


if __name__ == "__main__":
    test_build_dataloader_multi_gpu_test()