import pathlib
import json
import random

text_2_picto_data = []
current_path = pathlib.Path(__file__).resolve().parent.parent / "arasaac"

# Liste de phrases aléatoires
sentences = [
    "Bonjour, comment allez-vous?",
    "Ceci est un exemple de texte.",
    "La programmation est passionnante.",
    "Bienvenue dans ce projet.",
    "C'est une belle journée.",
    "Les données sont importantes.",
    "Python est très utile.",
    "Continuons avec le code.",
    "L'audio est généré correctement.",
    "Merci pour votre attention."
]

# Parcourir les 10 premiers fichiers .wav
set_of_picto = list(current_path.glob("*.png"))[:10]

for sentence in sentences:
    text_2_picto_data.append({
        "text": sentence,
        "pictos": [picto.name for picto in set_of_picto]
    })

print(text_2_picto_data)

# Optionnel: sauvegarder en JSON
with open(pathlib.Path(__file__).resolve().parent / "text_picto.json", "w") as f:
    json.dump(text_2_picto_data, f, indent=2)