import os
import random


PROMPT_INSTRUCT_PICTO2TEXT = [
    "Peux-tu m'expliquer ce que signifient ces pictogrammes ?",
    "Que représentent ces pictogrammes ?",
    "Décris-moi ces pictogrammes.",
    "Quelle est la signification de ces symboles ?",
    "Interprète ces pictogrammes pour moi.",
]

PROMPT_INSTRUCT_COPY = [
    "Peux-tu copier cette phrase : ",
    "Copie exactement ce texte : ",
    "Reproduis mot pour mot : ",
    "Recopie fidèlement : ",
    "Fais un copier-coller de : ",
]

PROMPT_INSTRUCT_SPEECH2TEXT = PROMPT_INSTRUCT_SPEECH2TEXT = [
    "Peux-tu transcrire cet enregistrement ?",
    "Transcris ce que tu entends.",
    "Écris ce qui est dit dans cet audio.",
    "Que dit cet enregistrement ?",
    "Retranscris cet audio en texte.",
]

PROMPT_REMOVE_MARKDOWN = "Réponds en phrases simples à l'oral, sans mise en forme.\n"


PROMPT_ANSWERE_PICTO = "Peux tu repondres simplement à la question suivante qui est ecrite en pictogramme, attention il ne faut pas la transcrire: "
