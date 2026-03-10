import os
from pathlib import Path
import pytest
import torch
from panta_gen.processor.base_processor import PantaProcessor
import tempfile


@pytest.mark.parametrize(
    ("images_inputs", "model_name"),
    (
        (Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png", "mistralai/Ministral-3-3B-Base-2512"),
        ([Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png"], "mistralai/Ministral-3-3B-Base-2512"),
        ([Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png"] * 5, "mistralai/Ministral-3-3B-Base-2512"),
        (Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png", "mistralai/Ministral-3-3B-Base-2512"),
        ([Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png"], "mistralai/Ministral-3-3B-Base-2512"),
        ([Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png"] * 5, "mistralai/Ministral-3-3B-Base-2512")
    )
)
def test_simple_image_encoding(images_inputs, model_name):
    processor = PantaProcessor(text_model_name=model_name)
    processor.image_processor(images_inputs)


@pytest.mark.parametrize(
    "images_inputs",
    (
        [Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png"],
        [Path(__file__).resolve().parent.parent.parent / "data_exemples" / "11100.png"] * 5
    )
)

def test_simple_processor_on_images(images_inputs):
    processor = PantaProcessor()
    outputs = processor(
        images=images_inputs,
        return_tensors="pt",
        padding=True
    )


@pytest.mark.parametrize(
    "tokens",
    (
        list(range(5, 15)),
        torch.tensor(range(5, 15))
    )
)

def test_decoding_no_save(tokens):
    processor = PantaProcessor()
    with tempfile.TemporaryDirectory() as tmpdir:
        processor.image_processor.decode(tokens, path_to_save=os.path.join(tmpdir, "test.png"))
        assert not os.path.exists(os.path.join(tmpdir, "test.png"))



@pytest.mark.parametrize(
    "tokens",
    (
        list(range(5, 15)),
        torch.tensor(range(5, 15))
    )
)
def test_decoding_save(tokens):
    processor = PantaProcessor()
    with tempfile.TemporaryDirectory() as tmpdir:
        processor.image_processor.decode(tokens, remove_special_token=True, save_image=True, path_to_save=os.path.join(tmpdir, "test.png"))
        assert os.path.exists(os.path.join(tmpdir, "test.png"))




if __name__ == "__main__":
    test_decoding_save( list(range(5, 15)))