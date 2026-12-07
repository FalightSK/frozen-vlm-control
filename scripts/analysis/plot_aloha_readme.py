"""Render the README's ALOHA plots from archived count tables."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


ALOHA = Path(__file__).resolve().parents[2] / "evidence/aloha"
POSITION = ALOHA / "pickup_position"
EQUAL_TIME = ALOHA / "equal_pickup_time"
MODELS = ("GR00T", "Qwen")
MODEL_COLORS = ("#2878a5", "#d0792c")


def read_rows(name):
    with (POSITION / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def plot_position():
    rows = read_rows("pickup_by_cell.csv")
    dx = 3
    xs = np.arange(min(int(r["x_lower_cm"]) for r in rows),
                   max(int(r["x_lower_cm"]) for r in rows) + 2 * dx, dx)
    ys = np.arange(min(int(r["y_lower_cm"]) for r in rows),
                   max(int(r["y_lower_cm"]) for r in rows) + 2 * dx, dx)
    demos = [row for row in read_rows("training_estimates.csv") if row["project_split"] == "training_demo"]
    training, _, _ = np.histogram2d(
        [100 * float(row["estimated_y_m"]) for row in demos],
        [100 * float(row["estimated_x_m"]) for row in demos], bins=(ys, xs))
    if training.sum() != len(demos):
        raise ValueError("Training estimates fall outside the shared test grid")

    shape = training.shape
    counts = {model: np.zeros(shape) for model in MODELS}
    trials = {model: np.zeros(shape) for model in MODELS}
    for row in rows:
        j = (int(row["y_lower_cm"]) - ys[0]) // dx
        i = (int(row["x_lower_cm"]) - xs[0]) // dx
        counts[row["model"]][j, i] = int(row["sustained_pickups"])
        trials[row["model"]][j, i] = int(row["eligible_seed_reset_pairs"])
    if not np.array_equal(trials["GR00T"], trials["Qwen"]):
        raise ValueError("Pickup panels have different support")

    figure, axes = plt.subplots(1, 3, figsize=(11, 4.0), layout="constrained", sharey=True)
    panels = [training, *(counts[model] for model in MODELS)]
    titles = [f"Training demos ({len(demos)})", *(f"{m} pickups ({int(counts[m].sum())}/{int(trials[m].sum())})" for m in MODELS)]
    for index, (axis, grid, title) in enumerate(zip(axes, panels, titles)):
        support = None if index == 0 else trials[MODELS[index - 1]]
        values = grid if support is None else np.ma.divide(grid, np.ma.masked_equal(support, 0))
        limit = grid.max() if index == 0 else 1
        image = axis.pcolormesh(xs, ys, values, cmap="Greys" if index == 0 else "Blues",
                                vmin=0, vmax=limit, edgecolors="#dddddd", linewidth=.4)
        for j, i in np.ndindex(grid.shape):
            if support is not None and not support[j, i]:
                continue
            label = str(int(grid[j, i])) if support is None else f"{int(grid[j, i])}/{int(support[j, i])}"
            axis.text(xs[i] + dx / 2, ys[j] + dx / 2, label, ha="center", va="center",
                      fontsize=8, color="white" if values[j, i] > .58 * limit else "#202630")
        axis.set(xlabel="Starting cube X (cm)", title=title, aspect="equal")
        if index != 1:
            figure.colorbar(image, ax=axis if index == 0 else list(axes[1:]), shrink=.76,
                            label="Demo count" if index == 0 else "Pickup fraction",
                            ticks=MaxNLocator(integer=True) if index == 0 else [0, .25, .5, .75, 1])
    axes[0].set_ylabel("Starting cube Y (cm)")
    figure.suptitle("ALOHA training coverage and sustained pickup by starting position")
    figure.savefig(POSITION / "training_and_pickup_heatmap.png", dpi=150)
    plt.close(figure)


def plot_equal_time():
    receipt = json.loads((EQUAL_TIME / "summary.json").read_text(encoding="utf-8"))
    n = receipt["pair_count"]
    figure, axis = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for index, (model, color) in enumerate(zip(MODELS, MODEL_COLORS)):
        counts = [receipt[field][model] for field in
                  ("archived_baseline_r4_count_by_backbone", "equal_window_r4_count_by_backbone")]
        bars = axis.bar(np.arange(2) + (index - .5) * .35, counts, width=.35, color=color, label=model)
        axis.bar_label(bars, labels=[f"{count}/{n}" for count in counts], padding=4)
    axis.set(xticks=[0, 1], xticklabels=["Original 400-action cap", "160 actions each after pickup"],
             ylabel="Successful transfers", ylim=(0, n * 1.13),
             title=f"ALOHA handover on the same {n} starts where both sustained pickup")
    axis.legend(frameon=False, loc="upper left")
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(EQUAL_TIME / "original_vs_equal_time.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    plot_position()
    plot_equal_time()
