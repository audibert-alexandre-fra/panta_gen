import pathlib
import json
import random

text_2_speech_data = []
current_path = pathlib.Path(__file__).resolve().parent / "audios"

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
wav_files = list(current_path.glob("*.wav"))[:10]

for audio_file in wav_files:
    text_2_speech_data.append({
        "speech_path": str(audio_file.relative_to(pathlib.Path(__file__).resolve().parent)),
        "text": random.choice(sentences)
    })

# Optionnel: sauvegarder en JSON
with open(current_path.parent / "text_speech.json", "w") as f:
    json.dump(text_2_speech_data, f, indent=2)