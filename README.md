# Panta

Modèle multimodal Panta : il prend en entrée du **texte**, des **pictogrammes** (ARASAAC) ou de la **parole**, et produit
en une seule passe du **texte**, des **pictogrammes** et de la **parole** (voix fixe).

Architecture *thinker / talker* : un LLM partagé (Ministral-3 8B Instruct) avec un encodeur de pictos (Pixtral + perceiver)
et un encodeur de parole (Whisper large-v3 + adapter), plus deux petits décodeurs autorégressifs branchés sur ses états
cachés, l'un pour la parole (codes BiCodec), l'autre pour les pictogrammes.

## Installation

```bash
pip install uv
uv sync
uv pip install -e .
uv pip install panta-common/
```

Aucun poids local n'est nécessaire : le modèle **et** son processor (tokenizer, extracteur Whisper, vocabulaire picto,
BiCodec) sont téléchargés depuis Hugging Face au premier lancement (~26 Go, mis en cache ensuite).

## Modèles disponibles

| Alias | Dépôt Hugging Face | Description |
|---|---|---|
| `grpo` (défaut) | [`audibeal74/panta_gene_grpo`](https://huggingface.co/audibeal74/panta_gene_grpo) | Modèle final : le modèle SFT dont les décodeurs parole et pictos ont été affinés par GRPO |
| `sft` | [`audibeal74/panta_gene_sft`](https://huggingface.co/audibeal74/panta_gene_sft) | Modèle SFT multitâche, avant GRPO |

Les deux modèles partagent exactement le même LLM, les mêmes encodeurs et le même processor (dont le BiCodec) :
seuls les décodeurs parole et pictos diffèrent. Poids en bfloat16.

## Pictogrammes ARASAAC

Les images des pictogrammes (entrée et rendu des pictos générés) sont dans le dataset
[`audibeal74/arasaac`](https://huggingface.co/datasets/audibeal74/arasaac) (licence CC BY-NC-SA, ARASAAC) :

```bash
hf download audibeal74/arasaac arasaac.zip --repo-type dataset --local-dir .
```

## Variables d'environnement

Créez un fichier `.env` à la racine du projet :

```env
PATH_TO_PICTO=./arasaac.zip   # chemin vers arasaac.zip (ou un dossier d'images ARASAAC)
TOKEN_HF=xxxxxxxxx       # optionnel : token Hugging Face (seulement pour un dépôt privé)
PANTA_MODEL=grpo         # optionnel : modèle par défaut des exemples (alias, dépôt Hugging Face ou dossier local)
```

## Choisir le modèle

Dans les exemples, le modèle se choisit, par ordre de priorité :

1. avec l'option `--model` : un alias (`grpo`, `sft`), un dépôt Hugging Face, ou un dossier local ;
2. sinon avec la variable `PANTA_MODEL` (`.env` ou environnement), mêmes valeurs ;
3. sinon `grpo`.

```bash
uv run python examples/question_text.py                     # modèle final (grpo)
uv run python examples/question_text.py --model sft         # modèle SFT
uv run python examples/question_text.py --model audibeal74/panta_gene_sft
uv run python examples/question_text.py --model /chemin/vers/un/export   # dossier produit par export_hf.py
PANTA_MODEL=sft uv run python examples/question_text.py
```

Les alias sont définis dans `MODELS` (`examples/common.py`) : pour ajouter un modèle, ajoutez-y une ligne.

## Exemples d'inférence

Chaque script affiche le modèle utilisé, le texte et les pictos, et enregistre dans `examples/outputs/<nom>/` :
`text.txt`, `picto.png` (pictogrammes côte à côte) et `speech.wav`. À lancer depuis la racine du dépôt.

**Transcription** (le contenu est transcrit ou recopié, pas de réponse) :

| Script | Entrée | Sortie |
|---|---|---|
| `examples/transcribe_text.py` | une phrase | la phrase recopiée, ses pictos et sa parole |
| `examples/transcribe_picto.py` | une suite de pictos | la phrase correspondante, ses pictos et sa parole |
| `examples/transcribe_speech.py` | un audio | sa transcription, ses pictos et sa parole |

**Question / réponse** (le modèle répond simplement, en FALC, puis donne les pictos et la parole de sa réponse) :

| Script | Entrée | Sortie |
|---|---|---|
| `examples/question_text.py` | une question écrite | la réponse, ses pictos et sa parole |
| `examples/question_picto.py` | une question en pictos | la réponse, ses pictos et sa parole |
| `examples/question_speech.py` | une question orale | la réponse, ses pictos et sa parole |

Pour changer l'entrée, modifiez l'échantillon passé à `run()` dans le script (clés `text_input`, `pictos_path_input`
— noms de fichiers ARASAAC, ex. `"2349.png"` — ou `speech_path_input` — chemin d'un `.wav`).

Sur CPU, compter quelques minutes par exemple (chargement du modèle compris) ; sur GPU, le modèle est placé
automatiquement sur `cuda`.

## Utilisation en Python

```python
import torch
from panta_gen.data_processing.collate_infer import TextToAllInferInstruct
from panta_gen.model.model import PantaMultiModal
from panta_gen.processor.base_processor import PantaProcessor

repo = "audibeal74/panta_gene_grpo"   # ou "audibeal74/panta_gene_sft"
processor = PantaProcessor.from_pretrained(repo)
model = PantaMultiModal.from_pretrained(repo, torch_dtype=torch.bfloat16).eval()

data, _ = TextToAllInferInstruct(processor)([{"text_input": "Pourquoi il faut se brosser les dents ?"}])
with torch.no_grad():
    output = model.generate(**data, processor=processor, output_picto=True, output_speech=True,
                            max_length_text=200, max_length_picto=100, max_length_audio=1500)

text = processor.tokenizer.decode(output["text"], skip_special_tokens=True)[0]
pictos = processor.decode_picto(output["picto"], remove_special_token=True)[0]        # ["6971.png", ...]
audio = processor.decode_audio(global_tokens=data["global_tokens"], semantic_tokens=output["audio"]["audio"])[0][0]
processor.audio_tokenizer.save_audio(audio, "speech.wav")
```

Les collates d'inférence (`src/panta_gen/data_processing/collate_infer.py`) construisent le même prompt qu'à
l'entraînement et ajoutent la voix (fixe) :

| Collate | Tâche |
|---|---|
| `Text2AllInferTranscribe` | texte → pictos + parole (texte recopié) |
| `PictoToAllInferTranscribe` | pictos → texte + pictos + parole |
| `SpeechToAllInferTranscribe` | parole → texte + pictos + parole |
| `TextToAllInferInstruct` | question écrite → réponse + pictos + parole |
| `PictoToAllInferInstruct` | question en pictos → réponse + pictos + parole |
| `SpeechToAllInferInstruct` | question orale → réponse + pictos + parole |

## Download arasaac.py


hf download audibeal74/arasaac arasaac.zip --repo-type dataset --local-dir .
