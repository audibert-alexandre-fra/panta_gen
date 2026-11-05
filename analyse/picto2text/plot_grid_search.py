"""Curves of the picto2text grid searches: adapter_decoder, then encoder_decoder (finetuning of the best adapter_decoder).

adapter_decoder: for each hyperparameter (lr, beta2, weight decay), the text loss is averaged over all the runs sharing
the same value, for the validation set and the train subset. The band is the min-max over these runs.
encoder_decoder: one curve per lr, the dashed line is the validation loss of the starting checkpoint.

The adapter_decoder experiment also contains a first grid with the same run names (10-29, old embeddings, logs in
logs_slurm/grid_search_old_embedding): only the runs started after START_ADAPTER_GRID are kept. In the encoder_decoder
experiment, runs without metrics (crash at the start) are ignored.

Reads jean_zay_ptt/mlflow.db (read-only), writes the figures and the .csv next to this script.

Usage: uv run --no-project --with matplotlib python analyse/picto2text/plot_grid_search.py
"""
import csv
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
MLFLOW_DB = ROOT_REPO / "jean_zay_ptt" / "mlflow.db"
RUN_PATTERN = r".*_lr_(.+)_beta2_(.+)_wd_(.+)"
ADAPTER = {"experiment": "picto_to_text_instruct_fp32_adapter_decoder_grid_search", "nb_steps": 20000}
ENCODER = {"experiment": "picto_to_text_instruct_fp32_encoder_decoder_grid_search", "nb_steps": 10000}
START_ADAPTER_GRID = datetime(2026, 10, 30, 12).timestamp() * 1000

EVAL, TRAIN = "eval_picto2text_text_loss", "train_picto2text_text_loss"
METRICS = {EVAL: "Validation", TRAIN: "Sous-ensemble du train"}
HYPERPARAMETERS = {
    "lr": ("Learning rate", ["1e-4", "5e-5", "2e-5", "1e-5"]),
    "beta2": ("β2", ["0.999", "0.98"]),
    "wd": ("Weight decay", ["0.01", "0.1"]),
}
# Ordinal blue ramp for the lr (the darkest is the highest lr), categorical slots (blue, orange) for the 2-level hyperparameters
COLORS = {
    "lr": ["#0d366b", "#256abf", "#5598e7", "#9ec5f4"],
    "beta2": ["#2a78d6", "#eb6834"],
    "wd": ["#2a78d6", "#eb6834"],
}
ENCODER_LR = ["2e-5", "1e-5", "5e-6", "2e-6", "1e-6"]
ENCODER_COLORS = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#86b6ef"]


def load_runs(experiment: str, nb_steps: int, min_start_time: float = 0) -> list[dict]:
    connection = sqlite3.connect(f"file:{MLFLOW_DB}?mode=ro&immutable=1", uri=True)
    query_runs = (
        "SELECT r.run_uuid, r.name FROM runs r JOIN experiments e ON r.experiment_id = e.experiment_id "
        "WHERE e.name = ? AND r.start_time >= ? ORDER BY r.start_time"
    )
    runs = []
    for run_uuid, name in connection.execute(query_runs, (experiment, min_start_time)).fetchall():
        run = {"name": name, **dict(zip(("lr", "beta2", "wd"), re.fullmatch(RUN_PATTERN, name).groups()))}
        for key in METRICS:
            rows = connection.execute("SELECT step, value FROM metrics WHERE run_uuid = ? AND key = ?", (run_uuid, key))
            run[key] = dict(rows)
        final = connection.execute(
            "SELECT value FROM metrics WHERE run_uuid = ? AND key = 'val_picto2text_text_loss'", (run_uuid,)
        ).fetchone()
        if final is not None:  # the final validation is logged at step nb_steps + 1
            run[EVAL][nb_steps] = final[0]
        if run[EVAL]:
            runs.append(run)
    connection.close()
    return runs


def style_ax(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("Step")
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)


def plot_adapter(runs: list[dict], hyperparameter: str) -> None:
    label, values = HYPERPARAMETERS[hyperparameter]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5), sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for value, color in zip(values, COLORS[hyperparameter]):
            group = [run[metric] for run in runs if run[hyperparameter] == value]
            # Step 0 (~5.4) crushes the y scale
            steps = sorted(set.intersection(*(set(curve) for curve in group)) - {0})
            per_step = {step: [curve[step] for curve in group] for step in steps}
            means = [sum(per_step[step]) / len(group) for step in steps]
            ax.fill_between(steps, [min(per_step[s]) for s in steps], [max(per_step[s]) for s in steps],
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(steps, means, color=color, linewidth=2, marker="o", markersize=5,
                    label=f"{label} = {value} ({len(group)} runs) : {means[-1]:.3f} à {steps[-1] // 1000}k")
        style_ax(ax, title)
    axes[0].set_ylabel("Loss texte")
    fig.suptitle(f"picto2text adapter_decoder : loss moyennée par {label} (bande = min-max)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CURRENT_PATH / f"grid_mean_{hyperparameter}.png", dpi=150)
    plt.close(fig)


def plot_encoder(runs: list[dict]) -> None:
    start_loss = {metric: runs[0][metric][0] for metric in METRICS}
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5))
    for ax, (metric, title) in zip(axes, METRICS.items()):
        ax.axhline(start_loss[metric], color="#6b6b68", linewidth=1.2, linestyle="--",
                   label=f"Checkpoint de départ : {start_loss[metric]:.4f}")
        for lr, color in zip(ENCODER_LR, ENCODER_COLORS):
            curve = next(run[metric] for run in runs if run["lr"] == lr)
            steps = sorted(curve)
            ax.plot(steps, [curve[s] for s in steps], color=color, linewidth=2, marker="o", markersize=5,
                    label=f"lr = {lr} : {curve[steps[-1]]:.4f} à {steps[-1] // 1000}k")
        style_ax(ax, title)
        ax.set_ylabel("Loss texte")
    fig.suptitle("picto2text encoder_decoder : loss par learning rate (vision tower + adapter, ~1 epoch)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CURRENT_PATH / "encoder_lr.png", dpi=150)
    plt.close(fig)


def write_results(runs: list[dict], file_name: str) -> None:
    steps_val = sorted({step for run in runs for step in run[EVAL]})
    steps_train = sorted({step for run in runs for step in run[TRAIN]})
    with open(CURRENT_PATH / file_name, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["lr", "beta2", "wd"] + [f"val_{s}" for s in steps_val] + [f"train_{s}" for s in steps_train])
        for run in sorted(runs, key=lambda r: r[EVAL][max(r[EVAL])]):
            writer.writerow([run["lr"], run["beta2"], run["wd"]]
                            + [round(run[EVAL].get(s, float("nan")), 4) for s in steps_val]
                            + [round(run[TRAIN].get(s, float("nan")), 4) for s in steps_train])


def main() -> None:
    runs_adapter = load_runs(**ADAPTER, min_start_time=START_ADAPTER_GRID)
    for hyperparameter in HYPERPARAMETERS:
        plot_adapter(runs_adapter, hyperparameter)
    write_results(runs_adapter, "results.csv")
    runs_encoder = load_runs(**ENCODER)
    plot_encoder(runs_encoder)
    write_results(runs_encoder, "results_encoder.csv")
    print(f"{len(runs_adapter)} + {len(runs_encoder)} runs -> {CURRENT_PATH}")


if __name__ == "__main__":
    main()
