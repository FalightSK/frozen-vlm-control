"""Audit and plot matched mild and stronger LIBERO paraphrase rollouts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "asset/durable/analysis/libero_paraphrases_v1/paired_results.csv"
NEW = ROOT / "asset/durable/analysis/libero_strong_paraphrases_v2/paired_comparisons.csv"
PROMPTS = ROOT / "docs/analysis/libero_paraphrases/strong_prompt_manifest.json"
OLD_DESIGN = ROOT / "asset/durable/analysis/libero_paraphrases_v1/design.json"
OLD_RUN_DIR = OLD.parent
OUT = ROOT / "docs/analysis/libero_paraphrases/strong"
SEEDS = (3, 4, 5)
TASKS = tuple(range(10))
STARTS = (14, 34)
MODELS = ("GR00T", "Qwen")
TASK_LABELS = (
    "middle drawer", "bowl to stove", "wine to cabinet", "bowl in drawer",
    "bowl to cabinet", "plate to stove front", "cheese in bowl", "turn on stove",
    "bowl to plate", "wine to rack",
)


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def boolean(value: str) -> bool:
    value = value.strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"Not a boolean value: {value!r}")
    return value in {"true", "1"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pairs(old_path: Path, new_path: Path) -> list[dict]:
    old = read(old_path)
    new = read(new_path)
    old_design = json.loads(OLD_DESIGN.read_text(encoding="utf-8"))
    strong_design = json.loads(PROMPTS.read_text(encoding="utf-8"))
    strong_prompts = {int(row["task_index"]): row for row in strong_design["prompts"]}
    key = lambda row: (row["model"], int(row["seed"]), int(row["task"]), int(row["start"]))
    expected = {(model, seed, task, start) for model in MODELS for seed in SEEDS
                for task in TASKS for start in STARTS}
    old_by_key, new_by_key = {key(row): row for row in old}, {key(row): row for row in new}
    if len(old) != 120 or len(new) != 120 or set(old_by_key) != expected or set(new_by_key) != expected:
        raise ValueError("Expected exactly one paired result per model × seed × task × start")

    pairs = []
    for item in sorted(expected):
        before, after = old_by_key[item], new_by_key[item]
        expected_old = old_design["prompts"][str(item[2])]
        expected_strong = strong_prompts[item[2]]
        exp = "exp05" if item[0] == "GR00T" else "exp06"
        canonical_path = OLD_RUN_DIR / f"{exp}_s{item[1]}_t{item[2]}_r{item[3]}_canonical.json"
        canonical_record = json.loads(canonical_path.read_text(encoding="utf-8"))
        if sha256_file(canonical_path) != after["canonical_source_sha256"]:
            raise ValueError(f"Reused canonical source hash differs for {item}")
        if (boolean(after["canonical_success"]) != bool(canonical_record["success"])
                or after["checkpoint_sha256"] != canonical_record["checkpoint_sha256"]
                or after["state_hash"] != canonical_record["state_hash"]
                or json.loads(after["view_hashes"]) != canonical_record["view_hashes"]):
            raise ValueError(f"Reused canonical checkpoint/state/views differ for {item}")
        if before["canonical_prompt"].strip().casefold() != after["canonical_prompt"].strip().casefold():
            raise ValueError(f"Canonical wording differs between runs for {item}")
        if (before["canonical_prompt"] != expected_old["canonical"]
                or before["near_prompt"] != expected_old["near"]
                or after["paraphrase_prompt"] != expected_strong["paraphrase"]
                or before["canonical_prompt"] != expected_strong["canonical"]):
            raise ValueError(f"Episode prompt differs from one of the locked prompt manifests for {item}")
        canonical = boolean(before["canonical_success"])
        if canonical != boolean(after["canonical_success"]):
            raise ValueError(f"Canonical outcome differs between runs for {item}")
        if before["canonical_prompt"].strip().casefold() == before["near_prompt"].strip().casefold():
            raise ValueError(f"Near prompt duplicates canonical for {item}")
        if after["canonical_prompt"].strip().casefold() == after["paraphrase_prompt"].strip().casefold():
            raise ValueError(f"Strong prompt duplicates canonical for {item}")
        pairs.append({
            "model": item[0], "seed": item[1], "task": item[2], "start": item[3],
            "canonical": canonical,
            "near": boolean(before["near_success"]),
            "strong": boolean(after["paraphrase_success"]),
            "canonical_prompt": before["canonical_prompt"],
            "near_prompt": before["near_prompt"],
            "strong_prompt": after["paraphrase_prompt"],
        })
    return pairs


def outcome_counts(rows: list[dict], condition: str) -> tuple[int, int]:
    gains = sum(not row["canonical"] and row[condition] for row in rows)
    losses = sum(row["canonical"] and not row[condition] for row in rows)
    return gains, losses


def plot_task_transitions(pairs: list[dict], path: Path) -> None:
    columns = (("GR00T", "near"), ("GR00T", "strong"),
               ("Qwen", "near"), ("Qwen", "strong"))
    values = np.zeros((len(TASKS), len(columns)))
    annotations = [["" for _ in columns] for _ in TASKS]
    for row_index, task in enumerate(TASKS):
        for col_index, (model, condition) in enumerate(columns):
            rows = [r for r in pairs if r["task"] == task and r["model"] == model]
            gains, losses = outcome_counts(rows, condition)
            values[row_index, col_index] = gains - losses
            annotations[row_index][col_index] = f"+{gains}/−{losses}"
    fig, ax = plt.subplots(figsize=(9.4, 6.3))
    image = ax.imshow(values, cmap="RdBu", vmin=-6, vmax=6, aspect="auto")
    ax.set_yticks(np.arange(10), TASK_LABELS)
    ax.set_xticks(np.arange(4), ["Near", "Additional", "Near", "Additional"])
    ax.set_xticks([0.5, 2.5], minor=True)
    ax.grid(which="minor", axis="x", color="black", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False)
    fig.suptitle("Paired task outcomes after rewording", y=.98)
    fig.text(.5, .935, "Each cell shows gained / lost successes out of six matched pairs",
             ha="center", fontsize=10)
    for r in range(10):
        for c in range(4):
            color = "white" if abs(values[r, c]) >= 5 else "black"
            ax.text(c, r, annotations[r][c], ha="center", va="center", fontsize=8, color=color)
    ax.text(0.25, 1.035, "GR00T", transform=ax.transAxes, ha="center", fontsize=11, weight="bold")
    ax.text(0.75, 1.035, "Qwen", transform=ax.transAxes, ha="center", fontsize=11, weight="bold")
    colorbar = fig.colorbar(image, ax=ax, shrink=.8, pad=.025)
    colorbar.set_label("Net success change (gains minus losses, of 6)")
    fig.subplots_adjust(top=.85, bottom=.11, left=.25, right=.88)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_outputs(pairs: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    task_rows = []
    for task in TASKS:
        for model in MODELS:
            rows = [r for r in pairs if r["task"] == task and r["model"] == model]
            record = {"task": task, "task_name": TASK_LABELS[task], "model": model, "n_pairs": len(rows)}
            for label in ("canonical", "near", "strong"):
                record[f"{label}_successes"] = sum(r[label] for r in rows)
                record[f"{label}_rate"] = sum(r[label] for r in rows) / len(rows)
            for label in ("near", "strong"):
                record[f"{label}_gains"], record[f"{label}_losses"] = outcome_counts(rows, label)
                record[f"{label}_net_change"] = record[f"{label}_gains"] - record[f"{label}_losses"]
            task_rows.append(record)
    seed_rows = []
    for seed in SEEDS:
        for model in MODELS:
            rows = [r for r in pairs if r["seed"] == seed and r["model"] == model]
            record = {"seed": seed, "model": model, "n_pairs": len(rows)}
            for label in ("canonical", "near", "strong"):
                record[f"{label}_successes"] = sum(r[label] for r in rows)
                record[f"{label}_rate"] = sum(r[label] for r in rows) / len(rows)
            for label in ("near", "strong"):
                record[f"{label}_gains"], record[f"{label}_losses"] = outcome_counts(rows, label)
                record[f"{label}_net_change"] = record[f"{label}_gains"] - record[f"{label}_losses"]
            seed_rows.append(record)
    for name, rows in (("by_task.csv", task_rows), ("by_training_seed.csv", seed_rows)):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    with (output / "matched_pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        columns = ["model", "seed", "task", "start", "canonical", "near", "strong",
                   "canonical_prompt", "near_prompt", "strong_prompt"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(pairs)
    plot_task_transitions(pairs, output / "task_transitions.png")

    lines = [
        "# LIBERO-Goal paraphrase comparison across all ten tasks", "",
        "This report compares the existing near paraphrase with one additional paraphrase for each task. The additional wording differs by varying amounts. Each comparison uses the same canonical episode and the same model, training seed, task, reset ID, checkpoint, and sampling seed.", "",
        "## How to read the figure", "",
        "Each cell summarizes six matched policy episodes for one task and model: three training seeds times two reset IDs. `+` counts episodes that failed with canonical wording but succeeded after rewording. `−` counts episodes that succeeded with canonical wording but failed after rewording. Cell color shows gains minus losses.", "",
        "![Paired wording changes across all ten tasks](task_transitions.png)", "",
        "## Aggregate paired results", "",
        "| Model | Wording condition | Pairs | Canonical successes | Reworded successes | Both succeed | Canonical only | Reworded only | Both fail | Net change |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        rows = [r for r in pairs if r["model"] == model]
        for condition, label in (("near", "Near paraphrase"), ("strong", "Additional paraphrase")):
            gains, losses = outcome_counts(rows, condition)
            both = sum(r["canonical"] and r[condition] for r in rows)
            both_fail = sum(not r["canonical"] and not r[condition] for r in rows)
            lines.append(f"| {model} | {label} | {len(rows)} | {sum(r['canonical'] for r in rows)} | {sum(r[condition] for r in rows)} | {both} | {losses} | {gains} | {both_fail} | {gains-losses:+d} |")
    lines += ["", "## Training seed results", "", "These are the independent head-training replicates. Each seed contributes 20 matched task/reset pairs per model. The same two reset IDs recur across seeds, so the 60 rows per model are not 60 independent environment starts.", "", "| Model | Seed | Canonical | Near paraphrase | Additional paraphrase | Near net change | Additional net change |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in seed_rows:
        lines.append(f"| {r['model']} | {r['seed']} | {r['canonical_successes']}/20 | {r['near_successes']}/20 | {r['strong_successes']}/20 | {r['near_net_change']:+d} | {r['strong_net_change']:+d} |")
    lines += ["", "## Scope", "", "The result tests these ten specific rewordings on the familiar task goals. The amount of wording change varies by prompt. It measures whether each trained policy keeps succeeding with these formulations. It does not test new goals or unrestricted language understanding. Per-task counts are descriptive, with six pairs per task and model. Compare model-level robustness using the three seed results, not all episodes as independent replications.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=OLD)
    parser.add_argument("--new", type=Path, default=NEW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    pairs = load_pairs(args.old, args.new)
    write_outputs(pairs, args.output)
    print(f"Summarized {len(pairs)} matched episodes for each of the three wording conditions")


if __name__ == "__main__":
    main()
