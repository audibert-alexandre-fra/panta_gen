"""Curves of the text2picto (adapter_decoder) grid search, averaged per hyperparameter.

For each hyperparameter (beta2, weight decay, lr), the picto loss is averaged over all the runs sharing
the same value (i.e. over the other two hyperparameters), for the validation set and the train subset.
The band is the min-max over these runs.

Reads jean_zay_ttp/mlflow.db (read-only), writes the figures and results.csv next to this script.

Usage: uv run --no-project --with matplotlib python analyse/text2picto/plot_grid_search.py
"""
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
MLFLOW_DB = ROOT_REPO / "jean_zay_ttp" / "mlflow.db"
EXPERIMENT_NAME = "text_to_picto_instruct_fp32_adapter_decoder_grid_search"
RUN_PREFIX = "text_to_picto_instruct_fp32_adapter_decoder_"
FINAL_STEP = 24000  # the final validation is logged at step nb_steps + 1

METRICS = {
    "eval_text2picto_picto_loss": "Validation",
    "train_text2picto_picto_loss": "Sous-ensemble du train",
}
HYPERPARAMETERS = {
    "beta2": ("β2", ["0.999", "0.95"]),
    "wd": ("Weight decay", ["0.01", "0.1"]),
    "lr": ("Learning rate", ["1e-4", "5e-5", "2e-5", "1e-5"]),
}
# Categorical slots (blue, orange) for the 2-level hyperparameters, ordinal blue ramp for the lr
COLORS = {
    "beta2": ["#2a78d6", "#eb6834"],
    "wd": ["#2a78d6", "#eb6834"],
    "lr": ["#0d366b", "#256abf", "#5598e7", "#9ec5f4"],
}


def load_runs() -> list[dict]:
    connection = sqlite3.connect(f"file:{MLFLOW_DB}?mode=ro", uri=True)
    runs = []
    query_runs = (
        "SELECT r.run_uuid, r.name, r.status FROM runs r JOIN experiments e ON r.experiment_id = e.experiment_id "
        "WHERE e.name = ?"
    )
    for run_uuid, name, status in connection.execute(query_runs, (EXPERIMENT_NAME,)):
        match = re.fullmatch(r"lr_(.+)_beta2_(.+)_wd_(.+)", name.removeprefix(RUN_PREFIX))
        run = {"name": name.removeprefix(RUN_PREFIX), "status": status, "lr": match[1], "beta2": match[2], "wd": match[3]}
        for key in METRICS:
            rows = connection.execute("SELECT step, value FROM metrics WHERE run_uuid = ? AND key = ?", (run_uuid, key))
            run[key] = {step: value for step, value in rows if step > 0}  # step 0 (~10.3) crushes the y scale
        final = connection.execute(
            "SELECT value FROM metrics WHERE run_uuid = ? AND key = 'val_text2picto_picto_loss'", (run_uuid,)
        ).fetchone()
        if final is not None:
            run["eval_text2picto_picto_loss"][FINAL_STEP] = final[0]
        runs.append(run)
    connection.close()
    return runs


def plot_hyperparameter(runs: list[dict], hyperparameter: str, beta2: str | None = None) -> None:
    """If beta2 is given, only the runs with this beta2 are averaged."""
    label, values = HYPERPARAMETERS[hyperparameter]
    if beta2 is not None:
        runs = [run for run in runs if run["beta2"] == beta2]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5), sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for value, color in zip(values, COLORS[hyperparameter]):
            group = [run[metric] for run in runs if run[hyperparameter] == value]
            per_step = defaultdict(list)
            for curve in group:
                for step, loss in curve.items():
                    per_step[step].append(loss)
            steps = sorted(per_step)
            means = [sum(per_step[step]) / len(per_step[step]) for step in steps]
            ax.fill_between(steps, [min(per_step[s]) for s in steps], [max(per_step[s]) for s in steps],
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(steps, means, color=color, linewidth=2, marker="o", markersize=5,
                    label=f"{label} = {value} ({len(group)} runs) : {means[-1]:.3f} à {steps[-1] // 1000}k")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Step")
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("Loss picto")
    subset = f", β2 = {beta2} uniquement" if beta2 is not None else ""
    fig.suptitle(f"text2picto adapter_decoder : loss moyennée par {label}{subset} (bande = min-max)", fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    suffix = f"_beta2_{beta2}" if beta2 is not None else ""
    fig.savefig(CURRENT_PATH / f"grid_mean_{hyperparameter}{suffix}.png", dpi=150)
    plt.close(fig)


def write_results(runs: list[dict]) -> None:
    steps = sorted({step for run in runs for step in run["eval_text2picto_picto_loss"]})
    with open(CURRENT_PATH / "results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "lr", "beta2", "wd", "status"] + [f"val_{s}" for s in steps]
                        + [f"train_{s}" for s in steps if s < FINAL_STEP])
        for run in sorted(runs, key=lambda r: r["eval_text2picto_picto_loss"].get(FINAL_STEP, float("inf"))):
            writer.writerow([run["name"], run["lr"], run["beta2"], run["wd"], run["status"]]
                            + [round(run["eval_text2picto_picto_loss"].get(s, float("nan")), 4) for s in steps]
                            + [round(run["train_text2picto_picto_loss"].get(s, float("nan")), 4)
                               for s in steps if s < FINAL_STEP])


def main() -> None:
    runs = load_runs()
    for hyperparameter in HYPERPARAMETERS:
        plot_hyperparameter(runs, hyperparameter)
    # beta2 = 0.95 penalizes the high lr much more: the lr effect is clearer with the beta2 retained
    plot_hyperparameter(runs, "lr", beta2="0.999")
    write_results(runs)
    print(f"{len(runs)} runs -> {CURRENT_PATH}")


if __name__ == "__main__":
    main()
