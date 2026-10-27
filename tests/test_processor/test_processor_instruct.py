from os import path
from pathlib import Path
import tempfile
import token
import pytest
import torch
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.read_config import read_config
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.data_processing.prompt_instruct import PROMPT_INSTRUCT_COPY_SPEECH, SYSTEM_PROMPT
from torch import nn
from transformers import DacModel

# Added by apply_chat_template(system_prompt=SYSTEM_PROMPT), only for the combo tasks
SYSTEM_TEMPLATE = "[SYSTEM_PROMPT]" + SYSTEM_PROMPT + "[/SYSTEM_PROMPT]"

@pytest.fixture
def processor():
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config_instruct" / "config.yaml")
    return PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )


def test_decoding_encoding_picto_processor(processor):
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    dataset = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)
    data = [picto["pictos_path"] for picto in dataset.dataset]
    encoding_picto = processor.encode_picto(data)
    decoding_picto = processor.decode_picto(encoding_picto["input_ids_picto"], remove_special_token=True)
    for picto, decode_picto in zip(data, decoding_picto):
        assert decode_picto == picto


def test_decoding_encoding_speech_processor(processor):
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2SPEECH)
    data = [picto["speech_path_output"] for picto in dataset.dataset]
    global_tokens, semantic_tokens = processor.encode_audio(data)
    decoding_audio = processor.decode_audio(global_tokens, semantic_tokens, save_audio=True)


def test_good_id(processor):
    assert processor.vocab_size_audio == 12296
    assert processor.text_id_token_audio == 0
    assert processor.vocab_size_picto == 13691
    assert processor.text_id_token_picto == 2
    assert processor.pad_token_id_audio == 1
    assert processor.pad_token_id_picto == 1
    assert processor.eos_token_id_picto == 3
    assert processor.eos_token_id_audio == 7
    assert processor.tokenizer.eos_token_id == 2


def test_chat_template_text_only(processor):
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello, how are you?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "I'm good, thank you!"}]},
    ]
    tokenized = processor.apply_chat_template(messages)
    print("Tokenized input:", tokenized)
    assert "[INST]Hello, how are you?[/INST]I'm good, thank you!</s>" == tokenized[0]


def test_chat_template_audio(processor):
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_speech.json"
    dataset = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2SPEECH)
    data = [picto["speech_path_input"] for picto in dataset.dataset]
    path_to_audio = data[0]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello, how are you?"}, {"type": "audio", "speech_path": path_to_audio}]},
    ]

    tokenized = processor.apply_chat_template(messages)
    assert tokenized[0] == "[INST]Hello, how are you?[AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][AUDIO][/INST]"


def test_chat_template_picto(processor):
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    dataset = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)
    data = [picto["pictos_path"] for picto in dataset.dataset]
    path_to_picto = data[0]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello, how are you?"}, {"type": "pictos", "pictos_path": path_to_picto}]},
    ]

    tokenized = processor.apply_chat_template(messages)
    assert tokenized[0] == '[INST]Hello, how are you?[IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG][IMG_END][/INST]'


if __name__ == "__main__":
    test_chat_template_picto(processor())


def test_chat_template_system_prompt_same_as_mistral(processor):
    """ Our template with system_prompt gives the same token ids as the official mistral_common template with our system prompt """
    question, answer = PROMPT_INSTRUCT_COPY_SPEECH + "Bonjour, comment allez-vous ?", "Bonjour, comment allez-vous ?"
    text, _ = processor.apply_chat_template(inputs=[
        {"role": "user", "content": [{"type": "text", "text": question}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ], system_prompt=SYSTEM_PROMPT)
    assert text.startswith(SYSTEM_TEMPLATE + "[INST]")
    input_ids = processor(text=[text], return_tensors="pt")["input_ids"][0].tolist()
    official = processor.tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        tokenize=True,
        continue_final_message=True,
    )
    assert input_ids == list(official["input_ids"])


def test_chat_template_system_prompt_can_not_be_given(processor):
    with pytest.raises(ValueError):
        processor.apply_chat_template(inputs=[
            {"role": "system", "content": [{"type": "text", "text": "Tu es un assistant."}]},
            {"role": "user", "content": [{"type": "text", "text": "Bonjour"}]},
        ])


def test_chat_template_no_system_prompt_by_default(processor):
    """ Without system_prompt (auxiliary tasks), same token ids as the official mistral_common template without system """
    question, answer = PROMPT_INSTRUCT_COPY_SPEECH + "Bonjour, comment allez-vous ?", "Bonjour, comment allez-vous ?"
    text, _ = processor.apply_chat_template(inputs=[
        {"role": "user", "content": [{"type": "text", "text": question}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ])
    assert text.startswith("[INST]")
    input_ids = processor(text=[text], return_tensors="pt")["input_ids"][0].tolist()
    official = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        tokenize=True,
        continue_final_message=True,
    )
    assert input_ids == list(official["input_ids"])
