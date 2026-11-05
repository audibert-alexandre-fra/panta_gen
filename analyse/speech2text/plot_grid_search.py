"""Curves of the speech2text grid searches: adapter_decoder, and encoder_decoder once it has metrics.

One curve per lr (a single beta2 and weight decay were tested), for the validation set and the train subset.
encoder_decoder: the dashed line is the validation loss of the starting checkpoint.

A resumed run is a new mlflow run with the same name: the runs with the same name are merged. The adapter_decoder runs
that were not resumed stop at 20k steps. The steps before 5k are not plotted for adapter_decoder: they crush the y scale.

Reads jean_zay_stt/mlflow.db (read-only), writes the figures and the .csv next to this script.

Usage: uv run --no-project --with matplotlib python analyse/speech2text/plot_grid_search.py
"""
import csv
import re
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURRENT_PATH = Path(__file__).resolve().parent
ROOT_REPO = CURRENT_PATH.parent.parent
MLFLOW_DB = ROOT_REPO / "jean_zay_stt" / "mlflow.db"
RUN_PATTERN = r".*_lr_(.+)_beta2_.+_wd_.+"
ADAPTER = {"experiment": "speech_to_text_instruct_fp32_adapter_decoder_grid_search", "nb_steps": 30000}
ENCODER = {"experiment": "speech_to_text_instruct_fp32_encoder_decoder_grid_search", "nb_steps": 13500}
FIRST_STEP_ADAPTER = 5000

EVAL, TRAIN = "eval_speech2text_text_loss", "train_speech2text_text_loss"
METRICS = {EVAL: "Validation", TRAIN: "Sous-ensemble du train"}
# Ordinal blue ramp (the darkest is the highest lr)
ADAPTER_LR = {"3e-3": "#0d366b", "1e-3": "#184f95", "3e-4": "#256abf", "1e-4": "#3987e5", "3e-5": "#5598e7", "1e-5": "#9ec5f4"}
ENCODER_LR = {"5e-6": "#0d366b", "2e-6": "#256abf", "1e-6": "#5598e7"}


def load_runs(experiment: str, nb_steps: int) -> list[dict]:
    connection = sqlite3.connect(f"file:{MLFLOW_DB}?mode=ro&immutable=1", uri=True)
    query_runs = (
        "SELECT r.run_uuid, r.name FROM runs r JOIN experiments e ON r.experiment_id = e.experiment_id "
        "WHERE e.name = ? ORDER BY r.start_time"
    )
    runs = {}
    for run_uuid, name in connection.execute(query_runs, (experiment,)).fetchall():
        run = runs.setdefault(name, {"lr": re.fullmatch(RUN_PATTERN, name)[1], **{key: {} for key in METRICS}})
        for key in METRICS:
            rows = connection.execute("SELECT step, value FROM metrics WHERE run_uuid = ? AND key = ?", (run_uuid, key))
            run[key].update(dict(rows))
        final = connection.execute(
            "SELECT value FROM metrics WHERE run_uuid = ? AND key = 'val_speech2text_text_loss'", (run_uuid,)
        ).fetchone()
        if final is not None:  # the final validation is logged at step nb_steps + 1
            run[EVAL][nb_steps] = final[0]
    connection.close()
    return [run for run in runs.values() if run[EVAL]]


def plot_runs(runs: list[dict], colors: dict[str, str], first_step: int, title: str, file_name: str, start_loss: dict | None = None) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5), sharey=start_loss is None)
    for ax, (metric, metric_title) in zip(axes, METRICS.items()):
        if start_loss is not None:
            ax.axhline(start_loss[metric], color="#6b6b68", linewidth=1.2, linestyle="--",
                       label=f"Checkpoint de départ : {start_loss[metric]:.4f}")
        for lr, color in colors.items():
            curve = next((run[metric] for run in runs if run["lr"] == lr), {})
            steps = [step for step in sorted(curve) if step >= first_step]
            if steps:
                ax.plot(steps, [curve[s] for s in steps], color=color, linewidth=2, marker="o", markersize=5,
                        label=f"lr = {lr} : {curve[steps[-1]]:.4f} à {steps[-1] / 1000:g}k")
        ax.set_title(metric_title, fontsize=11, loc="left")
        ax.set_xlabel("Step")
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    axes[0].set_ylabel("Loss texte")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CURRENT_PATH / file_name, dpi=150)
    plt.close(fig)


def write_results(runs: list[dict], file_name: str) -> None:
    steps_val = sorted({step for run in runs for step in run[EVAL]})
    steps_train = sorted({step for run in runs for step in run[TRAIN]})
    with open(CURRENT_PATH / file_name, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["lr", "last_step"] + [f"val_{s}" for s in steps_val] + [f"train_{s}" for s in steps_train])
        for run in sorted(runs, key=lambda r: r[EVAL][max(r[EVAL])]):
            writer.writerow([run["lr"], max(run[EVAL])]
                            + [round(run[EVAL].get(s, float("nan")), 4) for s in steps_val]
                            + [round(run[TRAIN].get(s, float("nan")), 4) for s in steps_train])


def main() -> None:
    runs_adapter = load_runs(**ADAPTER)
    plot_runs(runs_adapter, ADAPTER_LR, FIRST_STEP_ADAPTER, "speech2text adapter_decoder : loss par learning rate", "grid_lr.png")
    write_results(runs_adapter, "results.csv")
    runs_encoder = load_runs(**ENCODER)
    if runs_encoder:
        start_loss = {metric: runs_encoder[0][metric][0] for metric in METRICS}
        plot_runs(runs_encoder, ENCODER_LR, 0, "speech2text encoder_decoder : loss par learning rate (Whisper + adapter, ~1 epoch)",
                  "encoder_lr.png", start_loss=start_loss)
        write_results(runs_encoder, "results_encoder.csv")
    print(f"{len(runs_adapter)} + {len(runs_encoder)} runs -> {CURRENT_PATH}")


if __name__ == "__main__":
    main()
