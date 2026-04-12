from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import WhisperFeatureExtractor
from panta_gen.read_config import read_config
from transformers.tokenization_mistral_common import MistralCommonBackend

current_path = Path(__file__).resolve().parent
config = read_config(current_path.parent / "config_instruct" / "config.yaml")

tokenizer = MistralCommonBackend.from_pretrained(
    config["training"]["model_text"],
    model_max_length=2048,
)
tokenizer.save_pretrained(config["training"]["model_text"])


# extract = WhisperFeatureExtractor.from_pretrained(config["training"]["audio_encoder"]["name"])

# extract.save_pretrained(config["training"]["audio_encoder"]["name"])

# from transformers.tokenization_mistral_common import MistralCommonBackend

# tokenizer = MistralCommonBackend.from_pretrained(
#     "/home/getalp/audibeal/panta_genaratif/panta_gen/src/panta_gen/processor/mistralai/Ministral-3-8B-Base-2512",
#     model_max_length=100,
#     local_files_only=True,
#     trust_remote_code=False
# )