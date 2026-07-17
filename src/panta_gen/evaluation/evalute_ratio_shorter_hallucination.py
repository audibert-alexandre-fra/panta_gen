from pathlib import Path
import soundfile as sf

from panta_gen.data_processing.utils import read_json
from panta_gen.evaluation.metrics import normalize


dataset_name = "ester.json"
generated_data_path = "speech_to_text_instuct_encoder_ft_1e-5ester.json_all.json"


json_path = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "data_evaluation"
    / dataset_name
)

orginal_data  = read_json(path=json_path)
generated = read_json(path=generated_data_path)
real_index = 0
all_path = []
all_path_save = []
for index, single_data in enumerate(orginal_data):
    transcription = normalize(single_data["text"])
    if transcription != "":
        single_data_generated = generated["cases"][real_index]
        real_index += 1
        all_path_save.append(single_data["speech_path"])
        if single_data_generated["was_clipped"]:
            if transcription != single_data_generated["reference"]:
                raise
            else:
                all_path.append(single_data["speech_path"])



count_under_3s = 0

for path in all_path:
    info = sf.info(path)
    duration = info.frames / info.samplerate
    if duration < 3:
        count_under_3s += 1

ratio = count_under_3s / len(all_path) if all_path else 0

print(f"Ratio (<3 s) : {ratio:.2%}")




for path in all_path_save:
    info = sf.info(path)
    duration = info.frames / info.samplerate
    if duration < 3:
        count_under_3s += 1

ratio = count_under_3s / len(all_path_save) if all_path else 0

print(f"Ratio (<3 s) : {ratio:.2%}")

