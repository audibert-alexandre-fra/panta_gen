from pathlib import Path

from regex import P
import torch
from panta_gen.model.model import PantaMultiModal, PantaMultiModalConfig, build_config_model
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config

config = read_config(Path("/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/config_instruct/config_build_model_instruct.yaml"))
#config = read_config(Path("/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/config/config_test_common_voice.yaml"))
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)
config_model = build_config_model(config=config, processor=processor)
print("Build")
model = PantaMultiModal(config_model)
model.to(dtype=torch.bfloat16)
print(model.dtype,config["model"]["text_model"]["name"], config["model"]["audio_model"]["name"])
print("AVANT init:", next(model.text_model.audio_encoder.parameters()).dtype)
model.init_from_pretrained(
    name_text_model=config["model"]["text_model"]["name"],
    name_audio_model=config["model"]["audio_model"]["name"]
)
print("APRÈS init:", next(model.text_model.audio_encoder.parameters()).dtype)

save_path = "instruct"
print("Save")
model.save_pretrained(save_path)
print(type(config_model))
print("save config")
config_model.save_pretrained(save_path)  # si c'est un objet PretrainedConfig
print("reload")
model = PantaMultiModal.from_pretrained(f"/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/model/{save_path}")
print(model.dtype)
config = PantaMultiModalConfig.from_pretrained(f"/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/model/{save_path}")
print(config)

