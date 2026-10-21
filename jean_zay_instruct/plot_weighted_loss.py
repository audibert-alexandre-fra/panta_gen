"""Ranking of the runs of logs_slurm/ on the validation losses of their last checkpoint (final model).

For each loss with a non-zero weight in loss_weights.json, the runs are ranked (1 = lowest loss). The ranking score
of a run is the weighted mean of its ranks (lower is better). A loss with a weight of 0 (e.g. the speech losses) is
ignored in the score but still written in the ranking text file.

Usage:
    python plot_weighted_loss.py
    python plot_weighted_loss.py --weights my_weights.json --output_dir results/
"""
import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
PATTERN_VAL = re.compile(r"Validation loss: defaultdict\(<class 'float'>, (\{.*?\})\) ====")


def read_final_losses(path_err: Path) -> dict | None:
    """Return the validation losses of the final model (logged after 'End of training'), None if the run did not end."""
    text = path_err.read_text(errors="replace")
    if "End of training" not in text:
        return None
    text_after_end = text.split("End of training")[-1]
    losses = PATTERN_VAL.findall(text_after_end)
    return ast.literal_eval(losses[-1]) if losses else None


def ranking_scores(runs: dict[str, dict], weights: dict) -> dict[str, float]:
    """Weighted mean of the rank of each run over the losses with a non-zero weight."""
    used = {k: w for k, w in weights.items() if w != 0}
    scores = {name: 0.0 for name in runs}
    for loss_name, weight in used.items():
        sorted_runs = sorted(runs, key=lambda name: runs[name][loss_name])
        for rank, name in enumerate(sorted_runs, start=1):
            scores[name] += weight * rank
    total_weight = sum(used.values())
    return {name: score / total_weight for name, score in scores.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, default=HERE / "logs_slurm")
    parser.add_argument("--weights", type=Path, default=HERE / "loss_weights.json")
    parser.add_argument("--output_dir", type=Path, default=HERE)
    args = parser.parse_args()

    weights = json.loads(args.weights.read_text())
    runs = {}
    for path_err in sorted(args.logs.glob("*.err")):
        losses = read_final_losses(path_err)
        if losses is None:
            print(f"No final validation loss in {path_err.name} (run not finished?), skipped")
            continue
        missing = set(weights) - set(losses)
        if missing:
            raise KeyError(f"Losses missing in {path_err.name}: {missing}")
        runs[path_err.stem.removeprefix("instruct_")] = losses

    scores = ranking_scores(runs, weights)
    order = sorted(runs, key=lambda name: scores[name])

    # Ranking text: every loss is written, the ones not used in the score are marked with (*)
    loss_names = list(weights)
    headers = [k.removesuffix("_loss") + ("" if weights[k] != 0 else " (*)") for k in loss_names]
    name_col = max(len(n) for n in order) + 2
    lines = [
        "Ranking of the final checkpoints (score = weighted mean rank over the losses used, lower is better)",
        "(*) = loss with weight 0, not used in the score",
        "",
        f"{'rank':<6}{'run':<{name_col}}{'score':>8}" + "".join(f"{h:>{len(h) + 2}}" for h in headers),
    ]
    for rank, name in enumerate(order, start=1):
        lines.append(f"{rank:<6}{name:<{name_col}}{scores[name]:>8.2f}" + "".join(f"{runs[name][k]:>{len(h) + 2}.4f}" for k, h in zip(loss_names, headers)))
    text = "\n".join(lines)
    print(text)
    path_txt = args.output_dir / "ranking.txt"
    path_txt.write_text(text + "\n")
    print(f"\nRanking saved to {path_txt}")

    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(order)), 6))
    values = [scores[name] for name in order]
    bars = ax.bar(range(len(order)), values, color=["tab:green"] + ["tab:blue"] * (len(order) - 1))
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Ranking score (weighted mean rank, lower is better)")
    ax.set_title("Final checkpoints sorted by ranking score")
    fig.tight_layout()
    path_png = args.output_dir / "ranking.png"
    fig.savefig(path_png, dpi=150)
    print(f"Plot saved to {path_png}")


if __name__ == "__main__":
    main()
