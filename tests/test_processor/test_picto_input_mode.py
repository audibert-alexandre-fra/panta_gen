""" Tests for PantaProcessor picto_input_mode: "latent" (vision tower) vs "lemma" (french lemmas as text) """
import json
from pathlib import Path

import pytest
import torch

from panta_gen.data_processing.base_collate import GroupedPantaCollateInstruct
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate import PictoToTextCollate
from panta_gen.data_processing.collate_tokenize_instruct import CollatePreTokenizeInstructFunction
from panta_gen.data_processing.dataset import PantaDataset, UnifiedPantaDataset
from panta_gen.data_processing.sampler import GlobalTaskDistributedSampler
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import LEMMA_SEPARATOR, PantaProcessor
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
def processor_lemma() -> PantaProcessor:
    return _processor("lemma")


@pytest.fixture(scope="module")
def processor_latent() -> PantaProcessor:
    return _processor("latent")


def _img_token_id(processor: PantaProcessor) -> int:
    return processor.tokenizer(["[IMG]"])["input_ids"][0][1]


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        _processor("pixels")


def test_lemma_file_covers_picto_vocabulary(processor_lemma):
    vocab = json.load(open(ROOT / "src" / "panta_gen" / "processor" / "vocab_picto.json"))
    assert all(f"{v['id_arasaac']}.png" in processor_lemma.picto2lemma for v in vocab)


def test_format_pictos_input(processor_lemma, processor_latent):
    assert processor_lemma.format_pictos_input(PICTOS) == LEMMA_SEPARATOR.join(["accrocher", "four", "ouvrir les yeux"])
    # Ids without extension and paths are accepted
    assert processor_lemma.format_pictos_input([10133, "some/dir/10135.png"]) == "accrocher | four"
    assert processor_latent.format_pictos_input(PICTOS) == "[IMG]" * 3 * processor_latent.nb_tokens_per_picto + "[IMG_END]"


def test_unknown_picto_lemma_raises(processor_lemma):
    with pytest.raises(KeyError):
        processor_lemma.format_pictos_input(["not_a_picto.png"])


def test_chat_template_lemma(processor_lemma):
    messages = [{"role": "user", "content": [{"type": "text", "text": "Question : "}, {"type": "pictos", "pictos_path": PICTOS}]}]
    assert processor_lemma.apply_chat_template(messages)[0] == "[INST]Question : accrocher | four | ouvrir les yeux[/INST]"


def test_picto_images(processor_lemma, processor_latent):
    assert processor_lemma.picto_images([PICTOS]) is None
    assert processor_latent.picto_images([PICTOS]) == [PICTOS]


def _combo_batch(processor: PantaProcessor) -> dict:
    dataset_single = PantaDataset(jsons_path=[str(JSON_COMBO)], task=AvailableTasks.PICTO2TEXTPICTOSPEECH)
    dataset = UnifiedPantaDataset(datasets=[dataset_single])
    sampler = GlobalTaskDistributedSampler(datasets=dataset, batch_size=2, rank=0, world_size=1, shuffle=False)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=2, collate_fn=GroupedPantaCollateInstruct(processor))
    return next(iter(dataloader))


def test_combo_collate_lemma_has_no_image(processor_lemma):
    batch = _combo_batch(processor_lemma)
    assert "pixel_values" not in batch
    assert "image_sizes" not in batch
    assert not (batch["input_ids"] == _img_token_id(processor_lemma)).any()
    # Outputs are unchanged by the input mode
    for key in ["labels", "input_ids_picto", "labels_picto", "input_ids_speech", "labels_speech"]:
        assert key in batch


def test_combo_collate_outputs_independent_of_mode(processor_lemma, processor_latent):
    batch_lemma = _combo_batch(processor_lemma)
    batch_latent = _combo_batch(processor_latent)
    assert "pixel_values" in batch_latent
    # Same target text: non-masked labels are identical
    for lab_lemma, lab_latent in zip(batch_lemma["labels"], batch_latent["labels"]):
        assert lab_lemma[lab_lemma != -100].tolist() == lab_latent[lab_latent != -100].tolist()
    assert torch.equal(batch_lemma["input_ids_speech"], batch_latent["input_ids_speech"])


def test_non_instruct_picto_collate_rejects_lemma(processor_lemma):
    batch = [{"pictos_path_input": PICTOS, "text_output": "Bonjour", "task": AvailableTasks.PICTO2TEXT}]
    with pytest.raises(NotImplementedError):
        PictoToTextCollate()(batch, processor_lemma)


def test_pre_tokenized_runtime_collate_lemma(processor_lemma):
    collate = CollatePreTokenizeInstructFunction(sampling_speaker_toker=0.0)
    ids = processor_lemma.tokenizer(["[INST]accrocher | four[/INST]"])["input_ids"][0]
    sample = {
        "input_ids": torch.tensor(ids),
        "attention_mask": torch.ones(len(ids), dtype=torch.long),
        "task": AvailableTasks.PICTO2TEXT,
        "pictos_path_input": [PICTOS[:2]],
    }
    inputs = collate([sample], processor_lemma)
    assert "pixel_values" not in inputs
    # A dataset pre-tokenized in latent mode must be rejected
    ids_img = processor_lemma.tokenizer(["[INST][IMG][IMG_END][/INST]"])["input_ids"][0]
    sample_img = dict(sample, input_ids=torch.tensor(ids_img), attention_mask=torch.ones(len(ids_img), dtype=torch.long))
    with pytest.raises(ValueError):
        collate([sample_img], processor_lemma)
