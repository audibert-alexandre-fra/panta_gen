import json
from logging import config
from pathlib import Path
from pickle import FALSE
import tempfile

import torch
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.collate_infer import PictoToaAllInfer, PictoToaAllInferInstruct, SpeechToAllInfer, SpeechToAllInferInstruct, Text2PictoInstruct, TextToAllInfer
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.model.model import PantaMultiModal, build_config, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config



def model():
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    processor = PantaProcessor(
        audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
    )
    config_model = build_config_model(config=config, processor=processor)
    model = PantaMultiModal(config_model)
    model.init_from_pretrained(
        name_text_model=config["model"]["text_model"]["name"],
        name_audio_model=config["model"]["audio_model"]["name"],
    )
    model.eval()
    return model




def test_inference_text_only(model):
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    processor = PantaProcessor(
        model_max_length=3000,
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4, 
    )
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_picto.json"
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2PICTO,
    )
    collate = Text2PictoInstruct(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate,
    )
    for (data, ground_truth) in dataloader:
        global_tokens = torch.ones((2, 32)) * 100
        output = model.generate(**data, processor=processor, global_tokens=global_tokens)
        #assert processor.tokenizer.decode(output["text"], skip_special_tokens=True) == ground_truth["text"]
        break


def test_inference_picto(model):
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    processor = PantaProcessor(
        model_max_length=2000,
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4, 
    )
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_picto.json"
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.TEXT2PICTO,
    )
    collate = PictoToaAllInferInstruct(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate,
    )
    model.type(torch.float32)
    for (data, ground_truth) in dataloader:
        global_tokens = torch.ones((2, 32)) * 100
        output = model.generate(**data, processor=processor, global_tokens=global_tokens, output_picto=False, output_speech=False)
        print("============ PICTO INPUT ============")
        print(output)
        break



def test_inference_audio(model):
    config = read_config(
        Path(__file__).resolve().parent.parent.parent
        / "src"
        / "panta_gen"
        / "config"
        / "config.yaml"
    )
    processor = PantaProcessor(
        model_max_length=2000,
        audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
        text_model_name=config["model"]["text_model"]["name"],
        speech_model_str=config["model"]["audio_model"]["name"],
        compress_audio_ration=4, 
    )
    json_path = (
        Path(__file__).resolve().parent.parent.parent
        / "data_exemples"
        / "text_speech.json"
    )
    dataset = PantaDataset(
        jsons_path=[str(json_path)],
        task=AvailableTasks.SPEECH2TEXT,
    )
    collate = SpeechToAllInferInstruct(processor)
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate,
    )
    model.type(torch.float32)
    for (data, ground_truth) in dataloader:
        global_tokens = torch.ones((2, 32)) * 100
        output = model.generate(**data, processor=processor, global_tokens=global_tokens, output_picto=False, output_speech=False)
        print("============ AUDIO INPUT ============")
        print(output)
        break

if __name__ == "__main__":
    path_to_pre_trained_model = Path(__file__).resolve().parent.parent.parent / "src/panta_gen/model/test_panta_multimodal"
    model = PantaMultiModal.from_pretrained(path_to_pre_trained_model, local_files_only=True)
    test_inference_text_only(model)

