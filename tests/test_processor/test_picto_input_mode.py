""" Tests for PantaProcessor picto_input_mode: "latent" (vision tower) vs "id" (picto id embedding) """
from pathlib import Path

import pytest
import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import PictoToTextCollate
from panta_gen.data_processing.collate_tokenize_instruct import CollatePreTokenizeInstructFunction
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.model.panta_encoder import PICTO_ID_TOKEN_INDEX
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "src" / "panta_gen" / "config_instruct" / "config.yaml"
JSON_COMBO = ROOT / "data_exemples" / "picto_to_text_picto_speech.json"
PICTOS = ["10133.png", "10135.png", "10138.png"]


def _processor(mode: str) -> PantaProcessor:
    config = read_config(CONFIG_PATH)
    return PantaProcessor(
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        picto_input_mode=mode,
    )


@pytest.fixture(scope="module")
def processor_id() -> PantaProcessor:
    return _processor("id")


@pytest.fixture(scope="module")
def processor_latent() -> PantaProcessor:
    return _processor("latent")


def _img_token_id(processor: PantaProcessor) -> int:
    return processor.tokenizer(["[IMG]"])["input_ids"][0][1]


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        _processor("pixels")


def test_placeholder_is_one_token(processor_id):
    ids = processor_id.tokenizer([processor_id.format_pictos_input(PICTOS)])["input_ids"][0][1:]
    assert ids == [PICTO_ID_TOKEN_INDEX] * len(PICTOS)


def test_format_pictos_input(processor_id, processor_latent):
    assert processor_id.format_pictos_input(PICTOS) == processor_id.picto_id_token * 3
    assert processor_latent.format_pictos_input(PICTOS) == ("[IMG]" * processor_latent.nb_tokens_per_picto + "[IMG_END]") * 3


def test_encode_picto_ids_input(processor_id):
    picto2id = processor_id.image_processor.picto2id
    # Flattened over the batch, ids without extension and paths are accepted
    ids = processor_id.encode_picto_ids_input([PICTOS[:2], [10138, "some/dir/10133.png"]])
    assert ids.tolist() == [picto2id["10133.png"], picto2id["10135.png"], picto2id["10138.png"], picto2id["10133.png"]]


def test_chat_template_id(processor_id):
    messages = [{"role": "user", "content": [{"type": "text", "text": "Question : "}, {"type": "pictos", "pictos_path": PICTOS}]}]
    assert processor_id.apply_chat_template(messages)[0] == "[INST]Question : " + processor_id.picto_id_token * 3 + "[/INST]"


def _combo_batch(processor: PantaProcessor) -> dict:
    dataset_single = PantaDataset(jsons_path=[str(JSON_COMBO)], task=AvailableTasks.PICTO2TEXTPICTOSPEECH)
    dataset = UnifiedPantaDataset(datasets=[dataset_single])
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=2, collate_fn=GroupedPantaCollateInstruct(processor))
    return next(iter(dataloader))


def test_combo_collate_id_has_picto_ids_and_no_image(processor_id):
    batch = _combo_batch(processor_id)
    assert "pixel_values" not in batch
    assert "image_sizes" not in batch
    assert not (batch["input_ids"] == _img_token_id(processor_id)).any()
    # One picto id per placeholder
    assert batch["picto_ids_input"].numel() == (batch["input_ids"] == PICTO_ID_TOKEN_INDEX).sum().item()
    for key in ["labels", "input_ids_picto", "labels_picto", "input_ids_speech", "labels_speech"]:
        assert key in batch


def test_combo_collate_outputs_independent_of_mode(processor_id, processor_latent):
    batch_id = _combo_batch(processor_id)
    batch_latent = _combo_batch(processor_latent)
    assert "pixel_values" in batch_latent
    assert "picto_ids_input" not in batch_latent
    # Same target text: non-masked labels are identical
    for lab_id, lab_latent in zip(batch_id["labels"], batch_latent["labels"]):
        assert lab_id[lab_id != -100].tolist() == lab_latent[lab_latent != -100].tolist()
    assert torch.equal(batch_id["input_ids_speech"], batch_latent["input_ids_speech"])


def test_non_instruct_picto_collate_rejects_id(processor_id):
    batch = [{"pictos_path_input": PICTOS, "text_output": "Bonjour", "task": AvailableTasks.PICTO2TEXT}]
    with pytest.raises(NotImplementedError):
        PictoToTextCollate()(batch, processor_id)


def test_pre_tokenized_runtime_collate_id(processor_id):
    collate = CollatePreTokenizeInstructFunction(sampling_speaker_toker=0.0)
    ids = processor_id.tokenizer(["[INST]" + processor_id.format_pictos_input(PICTOS[:2]) + "[/INST]"])["input_ids"][0]
    sample = {
        "input_ids": torch.tensor(ids),
        "attention_mask": torch.ones(len(ids), dtype=torch.long),
        "task": AvailableTasks.PICTO2TEXT,
        "pictos_path_input": [PICTOS[:2]],
    }
    inputs = collate([sample], processor_id)
    assert "pixel_values" not in inputs
    assert inputs["picto_ids_input"].tolist() == processor_id.encode_picto_ids_input([PICTOS[:2]]).tolist()
    # A dataset pre-tokenized in latent mode must be rejected
    ids_img = processor_id.tokenizer(["[INST][IMG][IMG_END][/INST]"])["input_ids"][0]
    sample_img = dict(sample, input_ids=torch.tensor(ids_img), attention_mask=torch.ones(len(ids_img), dtype=torch.long))
    with pytest.raises(ValueError):
        collate([sample_img], processor_id)


def test_build_sub_batch_splits_picto_ids():
    from types import SimpleNamespace
    from panta_gen.training.utils import build_sub_batch
    P = PICTO_ID_TOKEN_INDEX
    batch = {
        "input_ids": torch.tensor([[1, P, P], [1, P, 5], [1, 5, 5], [1, P, P]]),
        "picto_ids_input": torch.tensor([10, 11, 12, 13, 14]),
    }
    sub_batches = build_sub_batch(total_batch_size=4, sub_batch_size=2, batch=batch, task=AvailableTasks.PICTO2TEXT,
                                  config=SimpleNamespace(image_token_index=10), nb_tokens_per_picto=4)
    assert [sb["picto_ids_input"].tolist() for sb in sub_batches] == [[10, 11, 12], [13, 14]]
