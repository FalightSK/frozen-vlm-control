"""Audit paired LIBERO paraphrase results and create compact reports/plots."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "asset/durable/analysis/libero_paraphrases_v1"
DEFAULT_OUTPUT = ROOT / "docs/analysis/libero_paraphrases"
EXPECTED_SEEDS = (3, 4, 5)
EXPECTED_STARTS = (14, 34)
EXPECTED_TASKS = tuple(range(10))
MODEL_ORDER = ("GR00T", "Qwen")
EXPERIMENTS = {"GR00T": "exp05", "Qwen": "exp06"}
STUDY = "libero_progression_120_v1/c6854e3ff020/libero"
TASK_SHORT = {
    0: "middle drawer", 1: "bowl → stove", 2: "wine → cabinet",
    3: "bowl in drawer", 4: "bowl → cabinet", 5: "plate → front",
    6: "cheese → bowl", 7: "turn on stove", 8: "bowl → plate",
    9: "wine → rack",
}
PAIR_CATEGORIES = ("both_success", "canonical_only", "near_only", "both_fail")
PAIR_LABELS = ("Both succeed", "Canonical only", "Near only", "Both fail")
PAIR_COLORS = ("#4c956c", "#bd4b4b", "#3478a8", "#aeb6bf")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validate_common_reset_provenance(rows: list[dict]) -> None:
    """Require one reset/image/environment across all heads and prompt pairs."""
    by_reset = defaultdict(list)
    by_seed_reset = defaultdict(list)
    for row in rows:
        by_reset[(int(row["task"]), int(row["start"]))].append(row)
        by_seed_reset[(int(row["seed"]), int(row["task"]), int(row["start"]))].append(row)
    for key, group in by_reset.items():
        if len(group) != len(MODEL_ORDER) * len(EXPECTED_SEEDS) * 2:
            raise ValueError(f"Reset {key} does not have all six heads and two prompts")
        for field in ("state_hash", "view_hashes", "environment_seed"):
            if len({json.dumps(row[field], sort_keys=True) for row in group}) != 1:
                raise ValueError(f"Reset bank differs across heads/conditions for task/start={key}: {field}")
    for key, group in by_seed_reset.items():
        if len({row["sampling_seed"] for row in group}) != 1:
            raise ValueError(f"Policy sampling seed differs across backbones/prompts for seed/task/start={key}")


def category(canonical_success: bool, near_success: bool) -> str:
    if canonical_success and near_success:
        return "both_success"
    if canonical_success:
        return "canonical_only"
    if near_success:
        return "near_only"
    return "both_fail"


def load_and_validate(run_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    design = read_json(run_dir / "design.json")
    prompt_path = ROOT / "data/libero/paraphrases.py"
    runner_path = ROOT / "scripts/analysis/run_libero_paraphrases.py"
    if design["prompt_file_sha256"] != sha256_file(prompt_path):
        raise ValueError("Paraphrase bank changed since the evaluation design was locked")
    if design["runner_sha256"] != sha256_file(runner_path):
        raise ValueError("Paraphrase runner changed since the evaluation design was locked")
    if tuple(design["starts"]) != EXPECTED_STARTS or tuple(design["seeds"]) != EXPECTED_SEEDS:
        raise ValueError("Run design does not match the locked starts/seeds")
    if tuple(sorted(map(int, design["prompts"]))) != EXPECTED_TASKS:
        raise ValueError("Run design does not contain all ten LIBERO-Goal tasks")

    rows = []
    for path in sorted(run_dir.glob("exp*_s*_t*_r*_*.json")):
        row = read_json(path)
        row["_path"] = path.name
        rows.append(row)
    expected_episodes = len(MODEL_ORDER) * len(EXPECTED_SEEDS) * len(EXPECTED_TASKS) * len(EXPECTED_STARTS) * 2
    if len(rows) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} completed episode files, found {len(rows)}")
    keys = [(r["model"], int(r["seed"]), int(r["task"]), int(r["start"]), r["condition"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate episode records found")

    prompts = design["prompts"]
    for row in rows:
        task = str(row["task"])
        if row["condition"] not in ("canonical", "near"):
            raise ValueError(f"Unexpected prompt condition in {row['_path']}")
        if row["instruction"] != prompts[task][row["condition"]]:
            raise ValueError(f"Prompt text does not match the locked design: {row['_path']}")
        if row["condition"] == "near" and row["instruction"].casefold().strip() == prompts[task]["canonical"].casefold().strip():
            raise ValueError(f"Near prompt collides with the canonical task wording: {row['_path']}")
        if len(row["view_hashes"]) != 2:
            raise ValueError(f"Expected two view hashes: {row['_path']}")

    locked_results = {}
    locked_checkpoints = {}
    for model in MODEL_ORDER:
        exp = EXPERIMENTS[model]
        for seed in EXPECTED_SEEDS:
            rel = Path(STUDY) / exp / f"seed_{seed:03d}" / "final_test"
            checkpoint = ROOT / "asset/durable/libero/evaluation_checkpoints" / (str(rel) + ".pt")
            result_path = ROOT / "asset/durable/libero/evaluation_results" / (str(rel) + ".json")
            locked = read_json(result_path)
            checkpoint_hash = sha256_file(checkpoint)
            if checkpoint_hash != locked["checkpoint_sha256"]:
                raise ValueError(f"Final-test checkpoint hash mismatch for {model} seed {seed}")
            locked_checkpoints[(model, seed)] = checkpoint_hash
            locked_results[(model, seed)] = {
                (int(r["task"]), int(r["initial_state_id"])): r
                for r in locked["results"] if r["condition"] == "canonical"
            }
    for row in rows:
        model, seed = row["model"], int(row["seed"])
        if row["checkpoint_sha256"] != locked_checkpoints[(model, seed)]:
            raise ValueError(f"Episode row checkpoint hash differs from locked final-test checkpoint: {row['_path']}")
        ref = locked_results[(model, seed)].get((int(row["task"]), int(row["start"])))
        if ref is None:
            raise ValueError(f"No archived canonical result for {row['_path']}")
        if bool(row["archived_canonical_success"]) != bool(ref["success"]):
            raise ValueError(f"Episode row's archived success flag differs from final-test result: {row['_path']}")
        if row["sampling_seed"] != ref["policy_sampling_seed"] or row["environment_seed"] != ref["environment_seed"]:
            raise ValueError(f"Episode row's seeds differ from final-test provenance: {row['_path']}")
        if row["state_hash"] != ref["initial_state_sha256"] or row["view_hashes"][0] != ref["initial_observation_sha256"]:
            raise ValueError(f"Episode row's reset/image differs from final-test provenance: {row['_path']}")

    validate_common_reset_provenance(rows)

    grouped = defaultdict(dict)
    for row in rows:
        key = (row["model"], int(row["seed"]), int(row["task"]), int(row["start"]))
        grouped[key][row["condition"]] = row
    if len(grouped) != expected_episodes // 2:
        raise ValueError(f"Expected {expected_episodes // 2} matched pairs, found {len(grouped)}")

    pairs = []
    for key, pair in sorted(grouped.items()):
        if set(pair) != {"canonical", "near"}:
            raise ValueError(f"Incomplete matched pair: {key}")
        canonical, near = pair["canonical"], pair["near"]
        paired_fields = ("state_hash", "view_hashes", "sampling_seed", "environment_seed", "checkpoint_sha256")
        mismatched = [field for field in paired_fields if canonical[field] != near[field]]
        if mismatched:
            raise ValueError(f"Paired input/provenance mismatch for {key}: {mismatched}")
        if canonical["archived_canonical_success"] != near["archived_canonical_success"]:
            raise ValueError(f"Archive reference differs across pair: {key}")
        task = key[2]
        design_prompt = prompts[str(task)]
        if canonical["instruction"] != design_prompt["canonical"] or near["instruction"] != design_prompt["near"]:
            raise ValueError(f"Canonical/near prompt assignment reversed for {key}")
        pairs.append({
            "model": key[0], "seed": key[1], "task": task, "start": key[3],
            "canonical_success": bool(canonical["success"]),
            "near_success": bool(near["success"]),
            "archived_canonical_success": bool(canonical["archived_canonical_success"]),
            "canonical_replay_agrees": bool(canonical["success"] == canonical["archived_canonical_success"]),
            "paired_outcome": category(bool(canonical["success"]), bool(near["success"])),
            "canonical_steps": int(canonical["steps"]), "near_steps": int(near["steps"]),
            "sampling_seed": canonical["sampling_seed"], "environment_seed": canonical["environment_seed"],
            "checkpoint_sha256": canonical["checkpoint_sha256"],
            "state_hash": canonical["state_hash"], "view_hashes": canonical["view_hashes"],
            "canonical_prompt": canonical["instruction"], "near_prompt": near["instruction"],
        })
    return design, rows, pairs


def aggregate(pairs: list[dict], keys: tuple[str, ...], name_fields: bool = False) -> list[dict]:
    groups = defaultdict(list)
    for pair in pairs:
        groups[tuple(pair[k] for k in keys)].append(pair)
    output = []
    for key, group in sorted(groups.items()):
        counts = {cat: sum(p["paired_outcome"] == cat for p in group) for cat in PAIR_CATEGORIES}
        canonical_n = sum(p["canonical_success"] for p in group)
        near_n = sum(p["near_success"] for p in group)
        replay_agree = sum(p["canonical_replay_agrees"] for p in group)
        row = dict(zip(keys, key))
        row.update({"n_pairs": len(group), "canonical_success_n": canonical_n,
                    "near_success_n": near_n, "near_minus_canonical_n": near_n - canonical_n,
                    "canonical_replay_agree_n": replay_agree,
                    "canonical_replay_mismatch_n": len(group) - replay_agree, **counts})
        if name_fields and "task" in keys:
            row["task_name"] = group[0]["canonical_prompt"]
        output.append(row)
    return output


def plot_paired_outcomes(task_model: list[dict], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 8.3))
    y_positions, labels = [], []
    y = 0
    for task in EXPECTED_TASKS:
        task_rows = [r for r in task_model if r["task"] == task]
        for model in MODEL_ORDER:
            row = next(r for r in task_rows if r["model"] == model)
            left = 0
            values = [row[k] for k in PAIR_CATEGORIES]
            for value, color in zip(values, PAIR_COLORS):
                ax.barh(y, value, left=left, color=color, edgecolor="white", linewidth=0.7)
                if value >= 2:
                    ax.text(left + value / 2, y, str(value), ha="center", va="center",
                            fontsize=8, color="white" if color != "#aeb6bf" else "#30343b")
                left += value
            y_positions.append(y)
            labels.append(f"Task {task}: {TASK_SHORT[task]} · {model}")
            y += 1
        y += 0.35
    ax.set_yticks(y_positions, labels, fontsize=8.5)
    ax.set_xlim(0, 6)
    ax.set_xticks(range(7))
    ax.set_xlabel("Matched canonical/near pairs (n=6 per task and backbone)")
    ax.set_title("What changed when only the wording changed?", fontsize=13, pad=28)
    fig.text(0.5, 0.94, "Across seeds 3–5 and two matched resets per seed; canonical-only is a near-prompt drop.",
             ha="center", fontsize=9, color="#454b52")
    ax.grid(axis="x", color="#e4e7ea", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in PAIR_COLORS]
    fig.legend(handles, PAIR_LABELS, ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, -0.01), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_report(output: Path, pairs: list[dict], task_model: list[dict], seed_task: list[dict],
                 overall: list[dict], canonical_mismatches: list[dict], design: dict) -> None:
    total = overall
    lines = [
        "# LIBERO near-paraphrase results",
        "",
        "## Protocol",
        "",
        "For each of the ten LIBERO-Goal instructions, the frozen-backbone policy was run with its canonical wording and one existing near paraphrase from the local prompt bank. The two episodes used the same task reset, environment seed, policy sampling seed, epoch-120 checkpoint, and image views. The audit also checks that each task/start state and both view hashes match across all six trained heads. Every run used the same official goal and 400-step horizon. No training ran.",
        "",
        "The ten near strings come from `data/libero/paraphrases.py`, not from newly authored prompts. Although `data/libero.__init__` re-exports the prompt bank, training examples derive `task_text` only from each canonical HDF5 filename in `data/libero/dataset.py`; no near variant is used to construct a training sample. For plate pushing, the preselected second near variant changes the verb to ‘slide’ and retains the stove-front destination. The bank's first near variant also contains that destination, so the selection is a locked choice, not a uniquely possible wording.",
        "",
        "The matched cohort is two reset IDs (14, 34) × ten tasks × three training seeds × two backbones = 120 pairs / 240 episodes. These resets are repeated across models and seeds; they are not additional training replicates.",
        "",
        "## Paired outcomes",
        "",
        "`Canonical only` is a success on canonical wording and a failure on near wording. `Near only` is the reverse. These paired counts are more informative than comparing two unpaired success rates.",
        "",
        "![Canonical versus near paired outcomes by task and backbone](paired_outcomes_by_task.png)",
        "",
        "### Aggregate by backbone",
        "",
        "| Backbone | Pairs | Canonical successes | Near successes | Both succeed | Canonical only | Near only | Both fail | Near minus canonical |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall:
        lines.append(f"| {row['model']} | {row['n_pairs']} | {row['canonical_success_n']} | {row['near_success_n']} | {row['both_success']} | {row['canonical_only']} | {row['near_only']} | {row['both_fail']} | {row['near_minus_canonical_n']:+d} |")
    lines.extend([
        "",
        "### By task and backbone (six matched pairs per row)",
        "",
        "| Task | Backbone | Canonical | Near | Both succeed | Canonical only | Near only | Both fail |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in task_model:
        task = int(row["task"])
        lines.append(f"| {task}: {TASK_SHORT[task]} | {row['model']} | {row['canonical_success_n']}/{row['n_pairs']} | {row['near_success_n']}/{row['n_pairs']} | {row['both_success']} | {row['canonical_only']} | {row['near_only']} | {row['both_fail']} |")
    lines.extend([
        "",
        "### By training seed and backbone (20 matched pairs per row)",
        "",
        "| Backbone | Seed | Canonical | Near | Both succeed | Canonical only | Near only | Both fail | Canonical replay agreement |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in aggregate(pairs, ("model", "seed")):
        lines.append(f"| {row['model']} | {row['seed']} | {row['canonical_success_n']}/{row['n_pairs']} | {row['near_success_n']}/{row['n_pairs']} | {row['both_success']} | {row['canonical_only']} | {row['near_only']} | {row['both_fail']} | {row['canonical_replay_agree_n']}/{row['n_pairs']} |")
    lines.extend([
        "",
        "### Canonical replay check",
        "",
    ])
    agree = sum(p["canonical_replay_agrees"] for p in pairs)
    lines.append(f"The fresh canonical replay agreed with the archived final-test success flag on **{agree}/{len(pairs)} pairs**.")
    if canonical_mismatches:
        lines.append("Mismatch records are listed in `canonical_replay_mismatches.csv`; the run must not be described as fully reproducible until these are explained.")
    else:
        lines.append("All canonical success flags match the archived results. Initial state and both camera-view hashes also match within each canonical/near pair.")
    lines.extend([
        "",
        "Detailed tables are in `per_seed_task.csv`, `per_task_backbone.csv`, and `per_seed_backbone.csv`. The summary JSON stores pair counts, prompt/source hashes, and checkpoint provenance.",
        "",
        "## Interpretation and scope",
        "",
        "A canonical-only pair is direct evidence that the mild wording change changed success on that same start; a near-only pair is an improvement under the new wording. The overall net count is descriptive and should be read alongside per-seed/task rows because tasks may differ. The test measures robustness to one near rewording per familiar goal, not arbitrary paraphrases, new tasks, or broad language generalization beyond this prompt bank. It does not identify whether a failure came from tokenization, frozen language features, or the action head.",
        "",
        "Recreate the report with `python scripts/analysis/summarize_libero_paraphrases.py --run-dir asset/durable/analysis/libero_paraphrases_v1 --output-dir docs/analysis/libero_paraphrases`.",
    ])
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    design, episode_rows, pairs = load_and_validate(args.run_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    task_model = aggregate(pairs, ("task", "model"), name_fields=True)
    seed_task = aggregate(pairs, ("model", "seed", "task"), name_fields=True)
    seed_model = aggregate(pairs, ("model", "seed"))
    overall = aggregate(pairs, ("model",))

    columns = ["model", "seed", "task", "task_name", "n_pairs", "canonical_success_n", "near_success_n",
               "near_minus_canonical_n", "both_success", "canonical_only", "near_only", "both_fail",
               "canonical_replay_agree_n", "canonical_replay_mismatch_n"]
    write_csv(args.output_dir / "per_seed_task.csv", seed_task, columns)
    write_csv(args.output_dir / "per_task_backbone.csv", task_model, [c for c in columns if c not in ("seed",)])
    write_csv(args.output_dir / "per_seed_backbone.csv", seed_model,
              ["model", "seed", "n_pairs", "canonical_success_n", "near_success_n", "near_minus_canonical_n",
               "both_success", "canonical_only", "near_only", "both_fail", "canonical_replay_agree_n", "canonical_replay_mismatch_n"])
    write_csv(args.output_dir / "overall_by_backbone.csv", overall,
              ["model", "n_pairs", "canonical_success_n", "near_success_n", "near_minus_canonical_n",
               "both_success", "canonical_only", "near_only", "both_fail", "canonical_replay_agree_n", "canonical_replay_mismatch_n"])
    mismatches = [dict(model=p["model"], seed=p["seed"], task=p["task"], start=p["start"],
                       archived=p["archived_canonical_success"], replay=p["canonical_success"])
                  for p in pairs if not p["canonical_replay_agrees"]]
    if mismatches:
        write_csv(args.output_dir / "canonical_replay_mismatches.csv", mismatches,
                  ["model", "seed", "task", "start", "archived", "replay"])
    plot_paired_outcomes(task_model, args.output_dir / "paired_outcomes_by_task.png")

    summary = {
        "matched_pairs": len(pairs), "episodes": len(episode_rows),
        "protocol": {"seeds": list(EXPECTED_SEEDS), "starts": list(EXPECTED_STARTS),
                     "tasks": list(EXPECTED_TASKS), "conditions": ["canonical", "near"],
                     "step_limit": 400, "same_goal_predicate": True},
        "canonical_replay_agreement_n": len(pairs) - len(mismatches),
        "canonical_replay_mismatch_n": len(mismatches),
        "canonical_replay_mismatches": mismatches,
        "by_task_and_backbone": task_model, "by_seed_and_task": seed_task,
        "by_seed_and_backbone": seed_model, "overall_by_backbone": overall,
        "prompt_file_sha256": design["prompt_file_sha256"],
        "runner_sha256": design["runner_sha256"],
        "summarizer_sha256": sha256_file(Path(__file__)),
        "checkpoint_sha256_by_model_seed": {
            f"{model}/seed_{seed}": group[0]["checkpoint_sha256"]
            for (model, seed), group in _group_pairs(pairs, ("model", "seed")).items()
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(args.output_dir, pairs, task_model, seed_task, overall, mismatches, design)
    print(f"Audited {len(pairs)} matched pairs ({len(episode_rows)} episodes); canonical replay agreement {len(pairs)-len(mismatches)}/{len(pairs)}")
    if mismatches:
        print("Canonical replay mismatches found; see canonical_replay_mismatches.csv", file=sys.stderr)
        return 2
    return 0


def _group_pairs(pairs: list[dict], keys: tuple[str, ...]) -> dict:
    groups = defaultdict(list)
    for pair in pairs:
        groups[tuple(pair[k] for k in keys)].append(pair)
    return groups


if __name__ == "__main__":
    raise SystemExit(main())
