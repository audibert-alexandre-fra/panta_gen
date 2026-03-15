import os
from tqdm import tqdm
from panta_gen.data_processing.utils import read_json, save_json


path = "/lustre/fsn1/projects/rech/oou/uid39ok/train"
data = read_json(os.path.join(path, "train.json"))
all_data = []
for key in tqdm(data):
    dict_input = {}
    dict_input["text"] = data[key]["trans"]
    dict_input["speech_path"] = [os.path.join(path, "audio.tar"), data[key]["path"].lstrip("./")]
    all_data.append(dict_input)
save_json(path="mls_dataset", data=all_data)
