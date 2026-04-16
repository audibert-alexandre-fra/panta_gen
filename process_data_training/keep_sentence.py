from math import cos

from panta_gen.data_processing.utils import read_json


data = read_json("vikidia-fr-picto_nllb_processed.json")
#shufflte data
import random
random.shuffle(data)
all_text = []
for i, item in enumerate(data):
    #remove "\n" in the text
    item["text"] = item["text"].replace("\n", " ")
    all_text.append(item["text"])
    if i > 200:
        break

#save txt file
with open("vikidia-fr-picto_nllb_processed.txt", "w") as f:
    for item in all_text:
        f.write("%s\n" % item)