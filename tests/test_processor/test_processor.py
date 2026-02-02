from pathlib import Path
import tempfile
import torch
from panta_gen.read_config import read_config
from panta_gen.data_processing.base_dataset import AvailableTasks
from panta_gen.data_processing.dataset import PantaDataset
from panta_gen.processor.base_processor import PantaProcessor
from torch import nn
from transformers import DacModel

def test_decoding_encoding_picto_processor():
    config = read_config(Path(__file__).resolve().parent.parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
    processor = PantaProcessor(
        audio_tokenizer=DacModel.from_pretrained("descript/dac_16khz"),
        text_model_name=config["processor"]["text_model_name"]["model"],
        speech_model_str=config["processor"]["speech_model_str"]["model"]
    )
    json_path = Path(__file__).resolve().parent.parent.parent / "data_exemples" / "text_picto.json"
    dataset = PantaDataset(jsons_path=[str(json_path)], task=AvailableTasks.TEXT2PICTO)
    data = [picto["pictos_path"] for picto in dataset.dataset]
    encoding_picto = processor.encode_picto(data)
    decoding_picto = processor.decode_picto(encoding_picto["input_ids_picto"], remove_special_token=True)
    for picto, decode_picto in zip(data, decoding_picto):
        assert decode_picto == picto

if __name__ == "__main__":
    test_decoding_encoding_picto_processor()
