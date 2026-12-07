"""Render the README's ALOHA coverage and pickup heat map."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


POSITION = Path(__file__).resolve().parents[2] / "evidence/aloha/pickup_position"
MODELS = ("GR00T", "Qwen")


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

    support = trials["GR00T"]
    difference = counts["GR00T"] - counts["Qwen"]
    gap = np.ma.divide(difference, np.ma.masked_equal(support, 0))
    palette = LinearSegmentedColormap.from_list("pickup_gap", ["#9b4410", "#ffffff", "#145681"])
    palette.set_bad("#dddddd")

    figure, (left, right) = plt.subplots(1, 2, figsize=(8.6, 4.9), layout="constrained", sharey=True)
    left.pcolormesh(xs, ys, training, cmap="Greys", vmin=0, vmax=training.max(),
                    edgecolors="#cccccc", linewidth=.5)
    image = right.pcolormesh(xs, ys, gap, cmap=palette, vmin=-1, vmax=1,
                             edgecolors="#cccccc", linewidth=.5)
    for j, i in np.ndindex(training.shape):
        x, y = xs[i] + dx / 2, ys[j] + dx / 2
        left.text(x, y, str(int(training[j, i])), ha="center", va="center",
                  color="white" if training[j, i] > .55 * training.max() else "#202630", fontsize=9)
        if support[j, i]:
            delta = int(difference[j, i])
            label = f"{delta:+d}" if delta else "0"
            right.text(x, y, f"{label}\n/{int(support[j, i])}", ha="center", va="center",
                       color="white" if abs(gap[j, i]) > .65 else "#202630", fontsize=9)
    left.set(title=f"Training demonstrations ({len(demos)})", ylabel="Starting cube Y (cm)")
    right.set(title="Extra pickups for GR00T / trials")
    for axis in (left, right):
        axis.set(xlabel="Starting cube X (cm)", aspect="equal")
    bar = figure.colorbar(image, ax=right, orientation="horizontal", shrink=.82, pad=.10,
                          ticks=[-1, 0, 1])
    bar.ax.set_xticklabels(["Qwen leads", "Tie", "GR00T leads"])
    bar.set_label("Difference in pickup fraction")
    figure.savefig(POSITION / "training_and_pickup_heatmap.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    plot_position()
