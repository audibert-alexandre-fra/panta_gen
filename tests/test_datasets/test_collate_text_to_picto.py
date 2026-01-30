from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

def test_collate_text_to_picto_simple():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1)
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        print(batch)


def test_collate_text_to_picto_encode_decode():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)
    batch_size = 4
    dataset_single.dataset = dataset_single.dataset[:batch_size]
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    dataset_single
                                ]
                            )
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        for text, data in zip(processor.decode(batch["input_ids"]), dataset_single.dataset):
            process = text.replace(processor.tokenizer.pad_token, "")
            ground_true = processor.tokenizer.bos_token + data['text'] + processor.tokenizer.eos_token
            assert process == ground_true, "The text is not the same"
    
    for batch in dataloader:
        for text, data in zip(processor.decode_picto(batch["input_ids_picto"]), dataset_single.dataset):
            ground_true = data["pictos_path"]
            assert text == ground_true, f"The picto is not the same process {text} ground_true {ground_true}"


def test_length():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)
    batch_size = 2
    dataset_single.dataset = dataset_single.dataset[:batch_size]
    dataset_single.dataset[0]["text"]*= 1000
    dataset_single.dataset[0]['pictos_path'] *= 100
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    dataset_single
                                ]
                            )
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        assert batch["input_ids_picto"].shape[0] <= 2048
        assert batch["input_ids"].shape[0] <= 2048


def test_manual():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)
    batch_size = 2
    dataset_single.dataset = dataset_single.dataset[:batch_size]
    dataset = UnifiedPantaDataset(datasets=
                                [
                                    dataset_single
                                ]
                            )
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=batch_size, rank=0, world_size=1, shuffle=False)
    processor = PantaProcessor(
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    ground_trues = [['TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'CLS', '10133.png', '10135.png', '10138.png', '10139.png', '10140.png', '10141.png', '10142.png', '10143.png', '10144.png', '10145.png', 'EOS'],
                    ['PAD', 'PAD', 'PAD', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'CLS', '10133.png', '10135.png', '10138.png', '10139.png', '10140.png', '10141.png', 'EOS']]
    for batch in dataloader:
        for ground_true, processed in zip(ground_trues, processor.decode_picto(batch["input_ids_picto"], remove_special_token=False)):
            print(len(ground_true), len(processed))
            assert processed == ground_true, f"The picto is not the same process {processed} ground_true {ground_true}"

if __name__ == "__main__":
    test_manual()
