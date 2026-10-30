from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer


def test_collate_picto_to_text_simple():
    #json_path = Path(__file__).resolve().parent.parent.parent / "datasets" / "train_processed.json"
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config_instruct" / "config.yaml")

    dataset = UnifiedPantaDataset(datasets=
                                [
                                    PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.PICTO2TEXT),
                                ]
                            )
    batch_size = 2
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1)
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"]
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        assert ['input_ids', 'attention_mask', 'pixel_values', 'image_sizes', 'labels', 'task'] == list(batch.keys())


def test_collate_text_to_picto_encode_decode():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.PICTO2TEXT)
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
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    for batch in dataloader:
        for text, data in zip(processor.decode(batch["input_ids"]), dataset_single.dataset):
            text = text.split('[/INST]')[1]
            process = text.replace(processor.tokenizer.pad_token, "")
            process = process.replace("[IMG]", "")
            ground_true = data['text'] + processor.tokenizer.eos_token
            assert process == ground_true, f"The text is not the same {process} != {ground_true}"



def test_manual():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.PICTO2TEXT)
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
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    picto = "[IMG]" * 4 + "[IMG_END]" # nb_tokens_per_picto [IMG] then [IMG_END] per picto
    prompt = "[INST]Traduis ces pictogrammes en une phrase en français :"
    ground_trues = [
        "<s>" + prompt + picto * 10 + "[/INST]Bonjour, comment allez-vous?</s>",
        "<pad>" * 19 + "<s>" + prompt + picto * 6 + "[/INST]Ceci est un exemple de texte.</s>"
        ]
    for batch in dataloader:
        outputs = list(processor.decode(batch["input_ids"]))
        print(outputs)
        assert outputs == ground_trues



def test_labels():
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    dataset_single = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.PICTO2TEXT)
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
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    # Only the answer (after [/INST]) is trained, left padded with -100
    targets = [
        [48227, 47010, 1044, 7739, 102026, 21938, 1063, 2],
        [1067, 22830, 1709, 1457, 18624, 1311, 40790, 1046, 2],
    ]
    img_token_id = processor.tokenizer(["[IMG]"])["input_ids"][0][1]
    img_end_token_id = processor.tokenizer(["[IMG_END]"])["input_ids"][0][1]
    for batch in dataloader:
        output = []
        for label, input_id in zip(batch["labels"], batch["input_ids"]):
            output.append(input_id[label != -100].tolist())
        print("output", processor.tokenizer.decode(output))
        print(batch["labels"])
        width = batch["labels"].shape[1]
        labels = torch.tensor([[-100] * (width - len(target)) + target for target in targets])
        # [IMG_END] is a single special token, one per picto (separator), never trained
        for input_id, nb_pictos in zip(batch["input_ids"], [10, 6]):
            assert (input_id == img_token_id).sum().item() == nb_pictos * processor.nb_tokens_per_picto
            assert (input_id == img_end_token_id).sum().item() == nb_pictos
        assert len(batch["pixel_values"]) == 16
        assert torch.all(torch.eq(batch["labels"], labels))
    



if __name__ == "__main__":
    test_manual()