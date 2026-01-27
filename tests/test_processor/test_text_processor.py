import pytest
from panta_gen.processor.base_processor import PantaProcessor


def test_simple_sentence_encoding():
    text_simple = "Bonjour à tous !"
    processor = PantaProcessor()
    outputs = processor(
        text=[text_simple],
        return_tensors="pt",
        padding=True
    )
    output_text = processor.tokenizer.decode(outputs["input_ids"][0])
    assert output_text == "<s>Bonjour à tous !"
    

if __name__ == "__main__":
    test_simple_sentence_encoding()