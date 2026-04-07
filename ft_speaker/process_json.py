from pathlib import Path
from panta_gen.data_processing.process_json import process_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config



config = read_config(Path(__file__).resolve().parent.parent / "src" / "panta_gen" / "config" / "config.yaml")
processor = PantaProcessor(
    audio_tokenizer = BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)

path_data = "final_cluster_with_absolute_path"
name_dataset = "data_ft"
process_json(json_path=Path(path_data).name + ".json", processor=processor, name_json=Path(name_dataset).name + "_processed")