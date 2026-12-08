""" Text metrics (metrics.evaluate_text_generation: BERTScore camembert, BLEU, METEOR, WER) of every results/<system>/results.jsonl,
per input modality (text / picto / speech, skipped when null). Output: results/scores_text.tsv
Usage (from src/panta_gen/evaluation/eval_instruct_v2/): python score_text.py """
import json
import sys
from pathlib import Path

import nltk

nltk.download = lambda *args, **kwargs: True  # data already in ~/nltk_data; the download in metrics.py hangs on the login nodes
from panta_gen.evaluation.metrics import evaluate_text_generation

RESULTS = Path(__file__).resolve().parent / "results"
SYSTEMS = sys.argv[1:]  # optional: only these results/<system> folders, output scores_text_<system>.tsv
lines = ["system\tinput\tn\tBERT_SCORE\tBLEU\tMETEOR\tWER"]
for path in sorted(RESULTS.glob("*/results.jsonl")):
    if SYSTEMS and path.parent.name not in SYSTEMS:
        continue
    rows = [json.loads(line) for line in open(path)]
    for modality in ("text", "picto", "speech"):
        key = f"generated_{modality}_answere_text"
        kept = [r for r in rows if r.get(key) is not None]
        if not kept:
            continue
        m = evaluate_text_generation([r["ground_true_answere_text"] for r in kept], [r[key] for r in kept])
        line = f"{path.parent.name}\t{modality}\t{len(kept)}\t{m['BERT_SCORE']:.4f}\t{m['BLEU'] * 100:.2f}\t{m['METEOR']:.4f}\t{m['WER']:.4f}"
        print(line, flush=True)
        lines.append(line)
(RESULTS / (f"scores_text_{'_'.join(SYSTEMS)}.tsv" if SYSTEMS else "scores_text.tsv")).write_text("\n".join(lines) + "\n")
