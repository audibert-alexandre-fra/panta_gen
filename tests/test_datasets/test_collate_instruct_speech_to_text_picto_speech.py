from pathlib import Path

import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from panta_gen.data_processing.prompt_instruct import PROMPT_ANSWER_SPEECH_QUESTION, SYSTEM_PROMPT


JSON_PATH = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "speech_to_text_picto_speech.json"
CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config_instruct" / "config.yaml"


def _build_dataloader(batch_size: int = 2, shuffle: bool = False) -> tuple[torch.utils.data.DataLoader, PantaDataset, PantaProcessor]:
    config = read_config(CONFIG_PATH)
    dataset_single = PantaDataset(jsons_path=[str(JSON_PATH)], task=AvailableTasks.SPEECH2TEXTPICTOSPEECH)
    dataset = UnifiedPantaDataset(datasets=[dataset_single])
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=batch_size, rank=0, world_size=1, shuffle=shuffle)
    processor = PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
    )
    collate_fn = GroupedPantaCollateInstruct(processor)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader, dataset_single, processor


def test_collate_speech_to_text_picto_speech_structure():
    dataloader, _, _ = _build_dataloader()
    for batch in dataloader:
        for key in [
            "input_ids",
            "attention_mask",
            "input_features",
            "attention_mask_audio_encoder",
            "input_ids_picto",
            "attention_mask_picto",
            "attention_mask_audio",
            "input_ids_speech",
            "labels",
            "labels_picto",
            "labels_speech",
            "task",
        ]:
            assert key in batch
        assert batch["input_ids"].shape == batch["attention_mask"].shape
        # The speech input is given to the speech encoder, there is no picto input
        assert "pixel_values" not in batch
        assert batch["input_features"].shape[0] == batch["input_ids"].shape[0]
        assert batch["attention_mask_audio_encoder"].shape[0] == batch["input_ids"].shape[0]
        assert batch["input_ids_picto"].shape == batch["attention_mask_picto"].shape
        assert batch["input_ids_speech"].shape == batch["attention_mask_audio"].shape
        assert batch["labels"].shape == batch["input_ids"].shape
        assert batch["labels_picto"].shape == batch["input_ids_picto"].shape
        assert batch["labels_speech"].shape == batch["input_ids_speech"].shape
        assert batch["task"] == AvailableTasks.SPEECH2TEXTPICTOSPEECH


def test_collate_speech_to_text_picto_speech_text_labels_masking():
    dataloader, _, processor = _build_dataloader()
    for batch in dataloader:
        labels = batch["labels"]
        input_ids = batch["input_ids"]
        # Padding must always be masked
        pad_positions = input_ids == processor.tokenizer.pad_token_id
        assert torch.all(labels[pad_positions] == -100)
        # Every sample should keep at least one supervised (non -100) text token
        assert torch.all((labels != -100).any(dim=1))


def test_collate_speech_to_text_picto_speech_picto_labels_masking():
    dataloader, _, processor = _build_dataloader()
    for batch in dataloader:
        labels_picto = batch["labels_picto"]
        input_ids_picto = batch["input_ids_picto"]
        ignored_positions = (
            (input_ids_picto == processor.image_processor.pad_token_id)
            | (input_ids_picto == processor.image_processor.text_token_id)
            | (input_ids_picto == processor.image_processor.bos_token_id)
        )
        assert torch.all(labels_picto[ignored_positions] == -100)
        assert torch.all((labels_picto != -100).any(dim=1))


def test_collate_speech_to_text_picto_speech_only_acoustic_tokens_are_learned():
    dataloader, _, processor = _build_dataloader()
    thresh = processor.audio_tokenizer.min_index_to_predict
    for batch in dataloader:
        input_ids_speech = batch["input_ids_speech"]
        labels_speech = batch["labels_speech"]
        valid = (labels_speech != -100) & (labels_speech != processor.audio_tokenizer.special_token.EOS_SEM)
        assert torch.all(input_ids_speech[valid] >= thresh)
        assert (labels_speech != -100).any()


def test_collate_speech_to_text_picto_speech_text_output_matches():
    dataloader, dataset_single, processor = _build_dataloader(batch_size=4)
    for batch in dataloader:
        for text, data in zip(processor.decode(batch["input_ids"]), dataset_single.dataset):
            generated = text.split("[/INST]")[1]
            generated = generated.replace(processor.tokenizer.pad_token, "")
            ground_true = data["text_output"] + processor.tokenizer.eos_token
            assert generated == ground_true, f"The text is not the same {generated} != {ground_true}"


def test_collate_speech_to_text_picto_speech_picto_output_matches():
    dataloader, dataset_single, processor = _build_dataloader(batch_size=4)
    for batch in dataloader:
        for pictos, data in zip(processor.decode_picto(batch["input_ids_picto"]), dataset_single.dataset):
            assert pictos == data["pictos_path_output"], f"The picto is not the same {pictos} != {data['pictos_path_output']}"


def test_collate_speech_to_text_picto_speech_audio_tokens_match_features():
    """ The number of [AUDIO] tokens of each sample matches the number of features kept from the speech encoder """
    dataloader, _, processor = _build_dataloader()
    audio_token_id = processor.tokenizer(["[AUDIO]"])["input_ids"][0][1]
    for batch in dataloader:
        nb_audio_tokens = (batch["input_ids"] == audio_token_id).sum(dim=1)
        expected = torch.floor(batch["attention_mask_audio_encoder"].sum(dim=1) / processor.compress_audio_ration).long()
        assert torch.all(nb_audio_tokens == expected)
        # The [AUDIO] tokens are part of the instruction: never learned
        assert torch.all(batch["labels"][batch["input_ids"] == audio_token_id] == -100)
        # One [BEGIN_AUDIO] and one end of audio token (<SPECIAL_26>) around the [AUDIO] tokens of each sample
        for token in ["[BEGIN_AUDIO]", "<SPECIAL_26>"]:
            token_id = processor.tokenizer([token])["input_ids"][0][1]
            assert torch.all((batch["input_ids"] == token_id).sum(dim=1) == 1)


def test_collate_speech_to_text_picto_speech_prompt():
    """ The imposed system prompt and the answer instruction are before the audio, in the user turn """
    dataloader, _, processor = _build_dataloader()
    for batch in dataloader:
        for text in processor.decode(batch["input_ids"]):
            text = text.replace(processor.tokenizer.pad_token, "")
            assert text.startswith(processor.tokenizer.bos_token + "[SYSTEM_PROMPT]" + SYSTEM_PROMPT + "[/SYSTEM_PROMPT][INST]" + PROMPT_ANSWER_SPEECH_QUESTION + "[BEGIN_AUDIO][AUDIO]")
