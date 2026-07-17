import json

import torch
from collections import Counter
import torchaudio

from panta_gen.data_processing.utils import read_json
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.read_config import read_config
from tqdm import tqdm


config = read_config("config_data.yaml")
processor = PantaProcessor(
    audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"],
    nb_tokens_per_picto=config["model"]["nb_tokens_per_picto"]
)

data_1 = read_json("data_ft_final_short_processed.json")
data_2 = read_json("speech2text_long_ft_processed.json")
final_data = data_1 + data_2

MIN_DURATION_SEC = 6.0


import soundfile as sf

def get_duration(path):
    info = sf.info(path)
    return info.frames / info.samplerate


all_global_tensors = []
skipped_error = 0
for index, data in tqdm(enumerate(final_data)):
    path = data["speech_path"]

    try:
        duration = get_duration(path)
    except Exception as e:
        print(f"[{index}] Impossible de lire la durée de {path}: {e}")
        skipped_error += 1
        continue


    try:
        a, b = processor.encode_audio([path])
    except Exception as e:
        print(f"[{index}] Erreur lors de l'encodage de {path}: {e}")
        continue

    all_global_tensors.extend(a)

    if index % 50 == 0:
        print(f"[{index}/{len(final_data)}] tokens collectés: {len(all_global_tensors)}")
    
    if index > 5000:
        break

print(f"Total audios > {MIN_DURATION_SEC}s traités: {len(all_global_tensors)}")

if len(all_global_tensors) == 0:
    raise RuntimeError("Aucun token global collecté, vérifie tes filtres/chemins.")

# --- Vote majoritaire par position pour construire le token global canonique ---

flat_tensors = [t.flatten().cpu() for t in all_global_tensors]

lengths = set(t.shape[0] for t in flat_tensors)
if len(lengths) != 1:
    raise ValueError(f"Les tokens globaux n'ont pas tous la même longueur: {lengths}")

stacked = torch.stack(flat_tensors, dim=0)  # shape (N_samples, G)

most_common_per_position = []
for pos in range(stacked.shape[1]):
    values = stacked[:, pos].tolist()
    counter = Counter(values)
    most_common_value, count = counter.most_common(1)[0]
    most_common_per_position.append(most_common_value)
    freq_pct = 100 * count / len(values)
    print(f"Position {pos}: token {most_common_value} présent dans {freq_pct:.1f}% des échantillons")

with open("global_token_canonical.json", "w") as f:
    json.dump(most_common_per_position, f)

print("Token global canonique sauvegardé dans global_token_canonical.json")