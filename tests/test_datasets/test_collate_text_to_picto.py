from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollate
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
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
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        assert list(batch.keys()) == ['input_ids', 'attention_mask', 'input_ids_picto', 'attention_mask_picto', 'labels', 'labels_picto', 'task']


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
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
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
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        assert batch["attention_mask"].shape == batch["input_ids"].shape, f"attention_mask {batch['attention_mask'].shape} input_ids {batch['input_ids'].shape}"
        assert batch["attention_mask_picto"].shape == batch["input_ids_picto"].shape, f"attention_mask_picto {batch['attention_mask_picto'].shape} input_ids_picto {batch['input_ids_picto'].shape}"
        assert batch["input_ids_picto"].shape[1] <= 2048, f"input_ids_picto {batch['input_ids_picto'].shape}"
        assert batch["input_ids"].shape[1] <= 2048, f"input_ids {batch['input_ids'].shape}"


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
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    ground_trues = [['TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'CLS', '10133.png', '10135.png', '10138.png', '10139.png', '10140.png', '10141.png', '10142.png', '10143.png', '10144.png', '10145.png', 'EOS'],
                    ['PAD', 'PAD', 'PAD', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'TEXT', 'CLS', '10133.png', '10135.png', '10138.png', '10139.png', '10140.png', '10141.png', 'EOS']]
    for batch in dataloader:
        for ground_true, processed in zip(ground_trues, processor.decode_picto(batch["input_ids_picto"], remove_special_token=False)):
            print(len(ground_true), len(processed))
            assert processed == ground_true, f"The picto is not the same process {processed} ground_true {ground_true}"


def test_attention_mask():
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
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        for input_ids, attention_mask in zip(batch["input_ids_picto"], batch["attention_mask_picto"]):
            for tokens, mask in zip(input_ids, attention_mask):
                if tokens == processor.image_processor.pad_token_id:
                    print(mask)
                    assert mask == 0
                else:
                    assert mask == 1


def test_labels():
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
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollate(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    labels_picto = torch.tensor([[-100, -100, -100, -100, -100, -100, -100, -100, -100, -100,    4,    5,
            7,    8,    9,   10,   11,   12,   13,   14,    3],
        [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100,
         -100, -100,    4,    5,    7,    8,    9,   10,    3]])
    labels = torch.tensor([[  -100,   -100,  48227,  47010,   1044,   7739, 102026,  21938,   1063,
              2],
        [  -100,   1067,  22830,   1709,   1457,  18624,   1311,  40790,   1046,
              2]])

    for batch in dataloader:
        print(batch["labels_picto"])
        assert torch.all(torch.eq(batch["labels_picto"], labels_picto))
        assert torch.all(torch.eq(batch["labels"], labels))

if __name__ == "__main__":
    test_labels()
