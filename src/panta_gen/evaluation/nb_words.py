from pathlib import Path
import re

def compter_mots(texte):
    """
    Compte les mots dans un texte français.
    Garde les lettres accentuées et les apostrophes.
    """
    mots = re.findall(r"\b[\wÀ-ÖØ-öø-ÿ'-]+\b", texte)
    return len(mots)

def moyenne_mots(dossier):
    dossier = Path(dossier)

    fichiers = list(dossier.glob("*.txt"))

    if not fichiers:
        print("Aucun fichier .txt trouvé.")
        return

    total = 0

    for fichier in fichiers:
        with open(fichier, "r", encoding="utf-8") as f:
            texte = f.read()

        nb_mots = compter_mots(texte)
        total += nb_mots

        print(f"{fichier.name} : {nb_mots} mots")

    moyenne = total / len(fichiers)

    print("\n----------------------")
    print(f"Nombre de fichiers : {len(fichiers)}")
    print(f"Moyenne : {moyenne:.2f} mots par fichier")

if __name__ == "__main__":
    dossier = input("Chemin du dossier : ")
    moyenne_mots(dossier)