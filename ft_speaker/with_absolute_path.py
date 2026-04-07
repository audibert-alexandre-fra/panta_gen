from panta_gen.data_processing.utils import read_json, save_json


data = read_json("final_cluster.json")
for i, key in enumerate(data):
    data[i]["speech_path"] = ["/home/getalp/audibeal/panta_genaratif/panta_gen/ft_speaker/final_cluster.tar", data[i]["speech_path"]]

save_json(data=data, path="final_cluster_with_absolute_path.json")