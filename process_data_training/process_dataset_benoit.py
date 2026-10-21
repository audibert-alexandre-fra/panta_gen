from pathlib import Path
from datasets import load_dataset
from panta_gen.data_processing.utils import save_json
from panta_gen.data_processing.process_json import process_json, save_json
import logging

from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


#logging.basicConfig(level=logging.DEBUG)
THRESHOLD_SCORE = 0.6

config = read_config(Path(__file__).resolve().parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)

def process_picto(picto):
    if isinstance(picto, str):
        if not picto.endswith(".png"):
            return picto + ".png"
    elif isinstance(picto, int or float):
        return str(int(picto)) + ".png"
    else:
        raise ValueError(f"Unknown picto type: {type(picto)}")

name_dataset = "benoitfavre/arasaac-lexicon-multi"
dataset = load_dataset(name_dataset)
train_dataset = dataset["train"]

all_outputs = []
all_picto = []
for index, sample in enumerate(train_dataset):
    lang = sample.get('lang', 'fra_Latn')
    if lang != "fra_Latn":
        continue
    try:
        single_dict = {}
        single_dict["text_output"] = sample["text"]
        single_dict["pictos_path_input"] = [process_picto(picto)for picto in sample['pictos'] if picto != ""]
        score = sample.get("score", 1)
        if score is not None and score > THRESHOLD_SCORE:
            all_outputs.append(single_dict)
            all_picto.extend(single_dict["pictos_path_input"])
    except Exception as e:
        print(e)
print(len(set(all_picto)))
print(len(all_outputs))
save_json(path=Path(name_dataset).name, data = all_outputs)
process_json(json_path=Path(name_dataset).name + ".json", processor=processor, name_json=Path(name_dataset).name + "_processed")