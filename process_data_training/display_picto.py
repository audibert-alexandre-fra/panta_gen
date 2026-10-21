from pathlib import Path

from panta_gen.evaluation.build_display_picto import create_pdf_vertical_images
from panta_gen.processor.audio_tokenizer import BiCodecPantaTokenizer
from panta_gen.processor.base_processor import PantaProcessor
from panta_gen.processor.image_processor import save_concatenated_image
from panta_gen.read_config import read_config


def prepare_comparison_data(
    models_ids: list[list[list[int]]],
    texts: list[str],
    processor,
    model_names: list[str] = None,
    output_dir: str = "picto_images"
) -> list[dict]:
    """
    Prépare les données pour create_pdf_vertical_images.
    Pour chaque phrase, génère une image par modèle.

    Paramètres
    ----------
    models_ids : list[list[list[int]]]
        Liste de N modèles, chaque modèle contenant une liste de séquences d'IDs.
        Forme : [modele_1_sequences, modele_2_sequences, ...]
    texts : list[str]
        Liste des textes.
    processor : PantaProcessor
        Le processor contenant image_processor.path_to_picto.
    model_names : list[str], optional
        Noms des modèles pour le label. Ex: ["Lou", "Alex", "Benoit_1", "Benoit_2"]
    output_dir : str
        Dossier où sauvegarder les images générées.

    Retourne
    --------
    list[dict] avec les clés : "text", "preds" (list de chemins), "score"
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    n_models = len(models_ids)
    if model_names is None:
        model_names = [f"modele_{i+1}" for i in range(n_models)]

    data = []
    for idx, text in enumerate(texts):
        preds = []
        for model_idx, (model_seqs, model_name) in enumerate(zip(models_ids, model_names)):
            if idx >= len(model_seqs):
                continue  # séquence manquante pour ce modèle

            seq = model_seqs[idx]
            # Convertir les IDs en chemins .png (supporte int et str)
            paths = [str(p) + ".png" for p in seq]

            save_path = os.path.join(output_dir, f"{model_name}_{idx}.png")
            save_concatenated_image(
                path_list=paths,
                path_to_save=save_path,
                path_to_picto=processor.image_processor.path_to_picto
            )
            preds.append(save_path)

        data.append({
            "text":  text,
            "preds": preds,   # liste de N images, une par modèle
            "score": {}
        })

    return data


config = read_config(str(Path(__file__).resolve().parent.parent / "src" / "panta_gen" / "config" / "config.yaml"))
processor = PantaProcessor(
    audio_tokenizer=BiCodecPantaTokenizer(device="cpu"),
    text_model_name=config["model"]["text_model"]["name"],
    speech_model_str=config["model"]["audio_model"]["name"],
    compress_audio_ration=config["model"]["audio_model"]["compresse_ratio"]
)

lou_path = [
    [6625, 16087, 7064, 6625, 37826, 38444],
    [6625, 10148, 2530, 5919, 6625, 5975, 4716, 27093, 9202, 5975, 4716, 27093, 9203],
    [34560, 21014, 6625, 7064, 38444, 8142, 8986, 34395, 39440, 6625, 7064, 38444, 30510, 8142, 7064, 2497, 30510, 2458],
]
alex_model = [
    [2599, 7064, 2255],
    [25020, 34045, 27093, 4672, 4624],
    [8142, 8986, 34395, 7064, 2497, 31148]
]
benoit_model_1 = [
    ["22147", "7064", "25792"],
    ["25020", "4765", "10218"],
    ["8142", "9058", "10191", "2497", "11317", "31148"]
]
benoit_model_2 = [
    [6624, 2255],
    [5975, 28429, 10218],
    [2432, 8985, 23718, 2458]  # virgule manquante corrigée
]

texts = [
"Travaillez avec des amis.",
"Coupez les extrémités des bananes",
"- Allez faire du shopping avec papa ou maman"
]

data = prepare_comparison_data(
    models_ids=[lou_path, alex_model, benoit_model_1, benoit_model_2],
    texts=texts,
    processor=processor,
    model_names=["Lou", "Alex", "Benoit_1", "Benoit_2"],
    output_dir="picto_images"
)

create_pdf_vertical_images(data, output_pdf="rapport_comparaison.pdf", examples_per_page=2)