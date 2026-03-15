import os
from tqdm import tqdm
from panta_gen.data_processing.utils import read_json, save_json


path = "/lustre/fsstor/projects/rech/oou/commun/pretraining_data/Panta_v0/SpeechData/aligned/manual_transc/mls_french/train"
data = read_json(os.path.join(path, "train.json"))
all_data = []
print(data)
for single_data in tqdm(data):
    print(single_data)
    dict_input = {}
    dict_input["text"] = single_data["trans"]
    dict_input["speech_path"] = [os.path.join(path, "audio.tar"), single_data["path"]]
    all_data.append(dict_input)
save_json(path="mls_dataset", data=all_data)
