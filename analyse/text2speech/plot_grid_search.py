"""Curves of the text2speech (adapter_decoder) grid search, averaged per hyperparameter.

For each hyperparameter (lr, beta2), the audio loss is averaged over all the runs sharing the same value
(i.e. over the other hyperparameter), for the validation set and the train subset. The band is the min-max
over these runs. The text loss is not plotted: the LLM is frozen, it is the same for all the runs.

A resumed run is a new mlflow run with the same name: the runs with the same name are merged. A step is only
plotted if all the runs of the group reached it: the mean does not jump when only some runs are resumed.

Reads jean_zay_tts/mlflow.db (read-only), writes the figures and results.csv next to this script.

Usage: uv run --no-project --with matplotlib python analyse/text2speech/plot_grid_search.py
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
MLFLOW_DB = ROOT_REPO / "jean_zay_tts" / "mlflow.db"
EXPERIMENT_NAME = "text_to_speech_instruct_fp32_adapter_decoder_grid_search"
RUN_PREFIX = "text_to_speech_instruct_fp32_adapter_decoder_"
NB_STEPS = 50000

METRICS = {
    "eval_text2speech_audio_loss": "Validation",
    "train_text2speech_audio_loss": "Sous-ensemble du train",
}
HYPERPARAMETERS = {
    "lr": ("Learning rate", ["5e-4", "1e-4", "5e-5", "2e-5", "1e-5"]),
    "beta2": ("β2", ["0.999", "0.95"]),
}
# Ordinal blue ramp for the lr (the darkest is the highest lr), categorical slots (blue, orange) for beta2
COLORS = {
    "lr": ["#0d366b", "#184f95", "#256abf", "#3987e5", "#86b6ef"],
    "beta2": ["#2a78d6", "#eb6834"],
}
# The legend stays in the empty area of each figure (between the lr 5e-4 and the other lr for the lr figure)
LEGEND_POSITIONS = {
    "lr": {"loc": "upper right", "bbox_to_anchor": (1.0, 0.8)},
    "beta2": {"loc": "lower left"},
}


def load_runs() -> list[dict]:
    connection = sqlite3.connect(f"file:{MLFLOW_DB}?mode=ro", uri=True)
    runs = {}
    query_runs = (
        "SELECT r.run_uuid, r.name FROM runs r JOIN experiments e ON r.experiment_id = e.experiment_id "
        "WHERE e.name = ? ORDER BY r.start_time"
    )
    for run_uuid, name in connection.execute(query_runs, (EXPERIMENT_NAME,)).fetchall():
        name = name.removeprefix(RUN_PREFIX)
        match = re.fullmatch(r"lr_(.+)_beta2_(.+)_wd_(.+)", name)
        run = runs.setdefault(name, {"name": name, "lr": match[1], "beta2": match[2], "wd": match[3],
                                     **{key: {} for key in METRICS}})
        for key in METRICS:
            rows = connection.execute("SELECT step, value FROM metrics WHERE run_uuid = ? AND key = ?", (run_uuid, key))
            run[key].update({step: value for step, value in rows if step > 0})  # step 0 (~10.2) crushes the y scale
        final = connection.execute(
            "SELECT value FROM metrics WHERE run_uuid = ? AND key = 'val_text2speech_audio_loss'", (run_uuid,)
        ).fetchone()
        if final is not None:  # the final validation is logged at step nb_steps + 1
            run["eval_text2speech_audio_loss"][NB_STEPS] = final[0]
    connection.close()
    return list(runs.values())


def plot_hyperparameter(runs: list[dict], hyperparameter: str) -> None:
    label, values = HYPERPARAMETERS[hyperparameter]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5), sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for value, color in zip(values, COLORS[hyperparameter]):
            group = [run[metric] for run in runs if run[hyperparameter] == value]
            steps = sorted(set.intersection(*(set(curve) for curve in group)))
            per_step = {step: [curve[step] for curve in group] for step in steps}
            means = [sum(per_step[step]) / len(group) for step in steps]
            ax.fill_between(steps, [min(per_step[s]) for s in steps], [max(per_step[s]) for s in steps],
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(steps, means, color=color, linewidth=2, marker="o", markersize=5,
                    label=f"{label} = {value} ({len(group)} runs) : {means[-1]:.3f} à {steps[-1] // 1000}k")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Step")
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, **LEGEND_POSITIONS[hyperparameter])
    axes[0].set_ylabel("Loss audio")
    fig.suptitle(f"text2speech adapter_decoder : loss moyennée par {label} (bande = min-max)", fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CURRENT_PATH / f"grid_mean_{hyperparameter}.png", dpi=150)
    plt.close(fig)


def write_results(runs: list[dict]) -> None:
    steps_val = sorted({step for run in runs for step in run["eval_text2speech_audio_loss"]})
    steps_train = sorted({step for run in runs for step in run["train_text2speech_audio_loss"]})
    with open(CURRENT_PATH / "results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "lr", "beta2", "wd"] + [f"val_{s}" for s in steps_val] + [f"train_{s}" for s in steps_train])
        for run in sorted(runs, key=lambda r: r["eval_text2speech_audio_loss"][max(r["eval_text2speech_audio_loss"])]):
            writer.writerow([run["name"], run["lr"], run["beta2"], run["wd"]]
                            + [round(run["eval_text2speech_audio_loss"].get(s, float("nan")), 4) for s in steps_val]
                            + [round(run["train_text2speech_audio_loss"].get(s, float("nan")), 4) for s in steps_train])


def main() -> None:
    runs = load_runs()
    for hyperparameter in HYPERPARAMETERS:
        plot_hyperparameter(runs, hyperparameter)
    write_results(runs)
    print(f"{len(runs)} runs -> {CURRENT_PATH}")


if __name__ == "__main__":
    main()
