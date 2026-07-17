import os
from pathlib import Path

from bert_score import score as bert_score

from panta_gen.data_processing.utils import read_json
from panta_gen.evaluation.metrics import normalize

os.environ["HF_HUB_OFFLINE"] = "1"

# Path to the dataset
dataset_name = "gold_label.json"
json_path = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "process_data_training"
    / dataset_name
)

# Load dataset
data = read_json(json_path)

# Normalize texts once
texts = [normalize(sample["text"]) for sample in data]

min_score = float("inf")

for reference in texts:
    _, _, f1 = bert_score(
        texts,                      # candidates
        [reference] * len(texts),   # same reference for all candidates
        model_type="camembert-base",
        num_layers=9,
    )

    batch_min = f1.min().item()
    min_score = min(min_score, batch_min)

print(f"Minimum BERTScore F1: {min_score:.4f}")