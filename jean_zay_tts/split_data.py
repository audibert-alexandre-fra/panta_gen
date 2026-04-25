from panta_gen.data_processing.utils import read_json, save_json


data = read_json("audiocite_tts_processed.json")
print(len(data))


nb_element = len(data) // 2
data_split_1 = data[:nb_element]
print("nb_data_split_1", len(data_split_1))
save_json("audiocite_tts_processed_split_1.json", data_split_1)

data_split_2 = data[nb_element:]
print("nb_data_split_2", len(data_split_2))
save_json("audiocite_tts_processed_split_2.json", data_split_2)


