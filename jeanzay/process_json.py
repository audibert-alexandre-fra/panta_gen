from pathlib import Path
from panta_gen.data_processing.process_json import process_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config


import os

path = "/lustre/fsstor/projects/rech/oou/commun/pretraining_data/Panta_v0/SpeechData/aligned/manual_transc/mls_french/train/audio.tar"

print("PATH =", path)
print("EXISTS =", os.path.exists(path))

path_data = "mls_dataset"

config = read_config(Path(__file__).resolve().parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)
from time import time
start_time = time()
process_json(json_path=Path(path_data).name + ".json", processor=processor, name_json=Path(path_data).name + "_processed")
print("====== TIME ======")
print(time() - start_time)