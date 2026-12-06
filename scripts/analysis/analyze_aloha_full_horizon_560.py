"""Account for the full-cohort ALOHA gap using verified saved horizon records."""
from pathlib import Path
from collections import Counter
import csv
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs/analysis/aloha_full_horizon_560"
MODELS = ("GR00T", "Qwen")
COLORS = ("#187965", "#c56927")
GROUPS = ("Both picked up", "Only GR00T picked up", "Only Qwen picked up", "Neither picked up")


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (OUT / "paired_paths.csv").open(newline="", encoding="utf-8") as stream:
        paths = {}
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["start"]), row["model"]
            if key in paths or row["observed_extended"] != "True":
                raise ValueError(f"Duplicate or unverified path: {key}")
            for event in ("s10", "r4"):
                full = int(row[f"{event}_extended"]) if row[f"{event}_extended"] else None
                original = int(row[f"{event}_by_400"]) if row[f"{event}_by_400"] else None
                if (full is not None and not 1 <= full <= 560) or (full if full and full <= 400 else None) != original:
                    raise ValueError(f"Invalid event cutoff: {key}/{event}")
                row[event] = full
            paths[key] = row
    expected = {(s, p, m) for s in (3, 4, 5) for p in range(10000, 10200) for m in MODELS}
    if paths.keys() != expected:
        raise ValueError("Expected 1,200 verified paths in the frozen matched cohort")

    pairs = []
    for seed in (3, 4, 5):
        for start in range(10000, 10200):
            g, q = (paths[seed, start, m] for m in MODELS)
            group = GROUPS[(0 if g["s10"] else 2) + (0 if q["s10"] else 1)]
            pairs.append({"seed": seed, "start": start, "pickup_group": group,
                          "groot_s10": g["s10"], "qwen_s10": q["s10"],
                          "groot_r4": g["r4"], "qwen_r4": q["r4"]})
    save_csv("pickup_handover_pairs_560.csv", pairs)
    groups = []
    for seed in ("all", 3, 4, 5):
        for name in GROUPS:
            rows = [p for p in pairs if p["pickup_group"] == name and seed in ("all", p["seed"])]
            counts = Counter((bool(p["groot_r4"]), bool(p["qwen_r4"])) for p in rows)
            g, q = counts[True, False], counts[False, True]
            groups.append({"seed": seed, "pickup_group": name, "matched_comparisons": len(rows),
                           "both_handover": counts[True, True], "groot_only_handover": g,
                           "qwen_only_handover": q, "neither_handover": counts[False, False],
                           "groot_handover": g + counts[True, True], "qwen_handover": q + counts[True, True],
                           "groot_minus_qwen": g - q})
    pooled = groups[:4]
    if (sum(g["groot_handover"] for g in pooled), sum(g["qwen_handover"] for g in pooled)) != (376, 277):
        raise ValueError("Event breakdown does not reconcile with the completed benchmark")
    save_csv("handover_by_pickup_group.csv", groups)

    late = []
    for (seed, start, model), row in sorted(paths.items()):
        if row["s10"] and row["s10"] > 400:
            late.append({"seed": seed, "start": start, "model": model, "pickup_action": row["s10"],
                         "actions_left_at_pickup": 560 - row["s10"], "handover_action": row["r4"],
                         "handover_by_deadline": bool(row["r4"])})
    save_csv("late_pickups.csv", late)
    time_rows = []
    for model in MODELS:
        for band, lo, hi in (("0–39", 0, 39), ("40–79", 40, 79),
                             ("80–119", 80, 119), ("120–159", 120, 159)):
            items = [p for p in late if p["model"] == model and lo <= p["actions_left_at_pickup"] <= hi]
            time_rows.append({"model": model, "actions_remaining": band, "late_pickups": len(items),
                              "handover_successes": sum(p["handover_by_deadline"] for p in items)})
    save_csv("late_pickups_by_time_remaining.csv", time_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharex=True, sharey=True, layout="constrained")
    for event, ax, title in zip(("s10", "r4"), axes, ("Sustained pickup", "Handover success (R4)")):
        for model, color in zip(MODELS, COLORS):
            times = sorted(row[event] for row in paths.values() if row["model"] == model and row[event])
            ax.step([0, *times, 560], [0, *range(1, len(times) + 1), len(times)],
                    where="post", color=color, label=model, linewidth=2)
        ax.axvline(400, linestyle="--", color="0.5", linewidth=1, label="Original deadline")
        ax.set(title=title, xlabel="Action from reset", xlim=(0, 560))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Cumulative successful runs (out of 600 per policy)")
    axes[1].legend(frameon=False)
    fig.savefig(OUT / "pickup_and_handover_timing.png", dpi=180)
    plt.close(fig)

    both = [p for p in pairs if p["pickup_group"] == GROUPS[0]]
    pickup_gap = pooled[1]["groot_minus_qwen"] + pooled[2]["groot_minus_qwen"]
    lines = ["# Where the ALOHA gap remains at action 560", "",
             "All 600 matched seed–reset comparisons are included. Each physical reset is reused across three independently trained heads per backbone. S10 means ten consecutive donor-contact actions off the table. Handover success is environment reward 4.", "",
             "| Pickup by 560 | Comparisons | GR00T handovers | Qwen handovers | GR00T lead |",
             "|---|---:|---:|---:|---:|"]
    for row in pooled:
        lines.append(f"| {row['pickup_group']} | {row['matched_comparisons']} | {row['groot_handover']} | {row['qwen_handover']} | {row['groot_minus_qwen']:+} |")
    lines.extend(["", f"Groups where exactly one policy picked up contribute a net **{pickup_gap:+}**; the both-pickup group contributes **{pooled[0]['groot_minus_qwen']:+}**. All groups sum to **+99**. This is an accounting of outcomes under the extended deadline.", "",
                  "![Cumulative sustained pickup and handover from reset](pickup_and_handover_timing.png)", "",
                  "## Time remaining after late pickup", "",
                  "A late pickup means first S10 at actions 401–560. Remaining actions are measured at the pickup confirmation. This describes available time; it does not estimate a handover ability with equal post-pickup time.", "",
                  "| Backbone | Actions left | Late pickups | Handover successes |",
                  "|---|---:|---:|---:|"])
    for row in time_rows:
        lines.append(f"| {row['model']} | {row['actions_remaining']} | {row['late_pickups']} | {row['handover_successes']} |")
    lines.extend(["", f"On the {len(both)} shared-pickup comparisons, the median paired Qwen-minus-GR00T pickup time is **{statistics.median(p['qwen_s10'] - p['groot_s10'] for p in both):g} actions**. Shared-pickup comparisons are selected by both policies' outcomes. The cumulative curves have a fixed 600-run denominator and retain all non-events through the deadline.", "",
                  "Reproduce from the repository root using the existing analysis environment:", "",
                  "`python scripts/analysis/analyze_aloha_full_horizon_560.py`", "",
                  "[Per-seed groups](handover_by_pickup_group.csv) · [Paired events](pickup_handover_pairs_560.csv) · [Late pickup timing](late_pickups.csv)", ""])
    (OUT / "pickup_gap_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
