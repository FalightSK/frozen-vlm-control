"""Regenerate the paper's paired ALOHA and LIBERO figures from archived counts."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript/figures"
ALOHA = ROOT / "evidence/aloha"
COLORS = {"GR00T": "#175d95", "Qwen": "#b44b12"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titleweight": "bold"})


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def grouped(ax, labels, series, limit):
    positions = np.arange(len(labels))
    for offset, (name, color) in zip((-.19, .19), COLORS.items()):
        bars = ax.bar(positions + offset, series[name], .36, color=color, label=name)
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, limit)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".9")


def pickup():
    rows = [r for r in read_rows(ALOHA / "full_horizon_560/handover_by_pickup_group.csv")
            if r["seed"] == "all"]
    assert sum(int(r["matched_comparisons"]) for r in rows) == 600
    summary = json.loads((ALOHA / "equal_pickup_time/summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.65), gridspec_kw={"width_ratios": [1.45, 1]})
    labels = [r["pickup_group"].replace(" picked up", "") + "\n(n=" +
              r["matched_comparisons"] + ")" for r in rows]
    grouped(axes[0], labels, {name: [int(r[{"GR00T": "groot_handover", "Qwen": "qwen_handover"}[name]]) for r in rows]
                              for name in COLORS}, 280)
    axes[0].set_title("A   Who sustained pickup by action 560?", fontsize=9)
    axes[0].set_ylabel("Completed transfers")
    grouped(axes[1], ["400 actions\nfrom reset", "160 actions\nafter pickup"],
            {name: [summary[k][name] for k in ("archived_baseline_r4_count_by_backbone",
                                              "equal_window_r4_count_by_backbone")]
             for name in COLORS}, 225)
    axes[1].set_title("B   Both picked up by 400", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False)
    fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.73, wspace=.22)
    fig.savefig(OUT / "pickup_and_time.pdf")
    plt.close(fig)


def wording():
    rows = read_rows(ROOT / "evidence/libero/paraphrases/strong/by_training_seed.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.58), sharey=True)
    for ax, seed in zip(axes, ("3", "4", "5")):
        series = {r["model"]: [int(r[k + "_successes"]) for k in ("canonical", "near", "strong")]
                  for r in rows if r["seed"] == seed}
        grouped(ax, ["Original", "Near", "Second"], series, 23)
        ax.set_title("Training seed " + seed, fontsize=9)
        ax.set_yticks(range(0, 21, 5))
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Successes out of 20")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False)
    fig.subplots_adjust(left=.08, right=.99, bottom=.14, top=.74, wspace=.12)
    fig.savefig(OUT / "libero_wording.pdf")
    plt.close(fig)


def deadlines():
    rows = read_rows(ALOHA / "full_horizon_560/by_seed_and_deadline.csv")
    fig, axes = plt.subplots(3, 1, figsize=(3.38, 4.35), sharex=True, sharey=True)
    for ax, seed in zip(axes, ("3", "4", "5")):
        for name, color in COLORS.items():
            data = [r for r in rows if r["seed"] == seed and r["model"] == name]
            ax.plot([int(r["cap"]) for r in data], [100 * float(r["success_rate"]) for r in data],
                    marker="o" if name == "GR00T" else "s", color=color, label=name)
        ax.set_yticks([20, 40, 60, 80])
        ax.set_ylim(10, 85)
        ax.grid(axis="y", color=".9")
        ax.text(.72, .05, "Seed " + seed, transform=ax.transAxes, fontsize=8)
    axes[1].set_ylabel("Transfer success (%)")
    axes[2].set_xticks([400, 450, 500, 560])
    axes[2].set_xlabel("Action limit from reset")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False)
    fig.subplots_adjust(left=.18, right=.96, bottom=.12, top=.90, hspace=.16)
    fig.savefig(OUT / "aloha_deadlines.pdf")
    plt.close(fig)


if __name__ == "__main__":
    pickup()
    wording()
    deadlines()
