from panta_gen.data_processing.utils import read_json, save_json


data = read_json("data_display_id.json")
all_data = []
for single_data in data:
    a = {}
    a["text"] = single_data["text"]
    a["pictos_path"] = single_data["pred"]
    all_data.append(a)

save_json(path="compare_60_35.json", data=all_data)