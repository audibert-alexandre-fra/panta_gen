import ast
import json

import pandas as pd

df = pd.read_csv("definitions.csv", sep="\t", header=None)
all_vocab = []
all_id = set()
nb_picto = 0
for index, row in df.iterrows():
    id = row[0]
    definition = row[2]
    lemma = ast.literal_eval(row[1])[0]
    if id in all_id:
        continue
    word = {"id": nb_picto,"id_arasaac": id, "definition": definition, "lemma": lemma}
    all_vocab.append(word)
    all_id.add(id)
    nb_picto += 1

assert [v["id"] for v in all_vocab] == list(range(len(all_vocab)))

with open("vocab_picto.json", "w", encoding="utf-8") as f:
    json.dump(all_vocab, f, ensure_ascii=False, indent=2)