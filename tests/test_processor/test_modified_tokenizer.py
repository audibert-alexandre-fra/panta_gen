""" We modify the behavior of the Mistral tokenzier to process special tokens"""

import pytest
from panta_gen.processor.base_processor import PantaProcessor


@pytest.mark.parametrize(
        ("model_name", "token_to_process"),
        [
            ("mistralai/Ministral-3-8B-Base-2512", "[IMG]"),
            ("mistralai/Ministral-3-8B-Base-2512", "[AUDIO]"),
            ("mistralai/Ministral-3-8B-Base-2512", "<s>"),
            ("mistralai/Ministral-3-8B-Base-2512", "</s>"),
            ("mistralai/Ministral-3-8B-Base-2512", "<pad>"),
            ("mistralai/Ministral-3-8B-Base-2512", "[AUDIO]"),
            ("mistralai/Ministral-3-3B-Base-2512", "[IMG]"),
            ("mistralai/Ministral-3-3B-Base-2512", "[AUDIO]"),
            ("mistralai/Ministral-3-3B-Base-2512", "<s>"),
            ("mistralai/Ministral-3-3B-Base-2512", "</s>"),
            ("mistralai/Ministral-3-3B-Base-2512", "<pad>"),
        ]
        )


def test_mistral_tokenizer(model_name, token_to_process):
    processor = PantaProcessor(
        text_model_name=model_name,
    )
    batch = processor(
        text=[token_to_process],
        return_tensors="pt",
        truncation=True,
    )
    assert len(batch["input_ids"][0]) == 2 # BOS and SPECIAL TOKEN

    