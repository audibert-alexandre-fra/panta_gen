from pathlib import Path
from panta_gen.data_processing.process_json import process_json
from panta_gen.data_processing.utils import read_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
import torch


config = read_config(Path(__file__).resolve().parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)

path = Path("final_cluster")
all_global_tokens = []
print(len(list(path.iterdir())))
# for i, data in enumerate(path.iterdir()):
#     if data.is_file():
#         global_token,_,_ = processor.audio_tokenizer.encode([str(data)])
#         all_global_tokens.append(global_token[0])
#         print(i, 10_000)

# all_global_tokens = torch.stack(all_global_tokens)
# # most present token for each colums
# most_present_tokens = torch.mode(all_global_tokens, dim=0).values
# print(most_present_tokens, len(most_present_tokens))