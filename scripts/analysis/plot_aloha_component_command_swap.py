"""Validate and visualize the 29-case ALOHA arm/gripper command-swap run."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "docs/analysis/aloha_sustained_pickup/command_swap/run_v1"
OUT = ROOT / "docs/analysis/aloha_sustained_pickup/command_swap/analysis_v1"
FACTORS = ("arm_only", "gripper_only", "full_8_action_swap")
RECIPIENTS = ("GR00T", "Qwen")
FACTOR_CHANNELS = {
    "arm_only": ("right_joint_1", "right_joint_2", "right_joint_3", "right_joint_4", "right_joint_5", "right_joint_6"),
    "gripper_only": ("right_gripper",),
    "full_8_action_swap": ("right_joint_1", "right_joint_2", "right_joint_3", "right_joint_4", "right_joint_5", "right_joint_6", "right_gripper"),
}
GROUPS = ("GR00T only", "Qwen only")
OUTCOME_CODES = {"R": 0, "L": 1, "S": 2, "F": 3}
COLORS = {"R": "#238b57", "L": "#c0392b", "S": "#2878a5", "F": "#e2e5e9"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_run() -> tuple[dict, list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    manifest = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("schema") != "aloha_component_command_swap_run_v1":
        raise RuntimeError("Component-swap run is incomplete or has an unexpected schema")
    if (manifest.get("seed_reset_case_count") != 29 or manifest.get("unique_physical_reset_hash_count") != 27
            or manifest.get("branch_count") != 232 or manifest.get("native_full_control_parity_pass_count") != 116):
        raise RuntimeError("Component-swap run counts do not match the locked 29-case design")
    if manifest.get("policy_inference_performed") or manifest.get("training_performed") or manifest.get("new_benchmark_rollout"):
        raise RuntimeError("Run manifest claims inference, training, or a new benchmark rollout")
    lock = RUN / "input_lock.json"
    if sha256(lock) != manifest.get("input_lock_sha256"):
        raise RuntimeError("Input-lock hash does not match the run manifest")

    receipts = manifest["summary_outputs"]
    for filename in ("branch_summary.csv", "per_action.csv", "control_parity.csv", "factor_effect_summary.csv"):
        path = RUN / filename
        expected = receipts[filename]
        if (not path.is_file() or path.stat().st_size != expected["size_bytes"]
                or sha256(path) != expected["sha256"]):
            raise RuntimeError(f"Run artifact hash mismatch: {filename}")
    branches = read_csv(RUN / "branch_summary.csv")
    actions = read_csv(RUN / "per_action.csv")
    parity = read_csv(RUN / "control_parity.csv")
    effects = read_csv(RUN / "factor_effect_summary.csv")
    if len(branches) != 232 or len(actions) != 5568 or len(parity) != 116:
        raise RuntimeError("CSV row counts do not match the run manifest")
    if len(effects) != 3 or {row["branch_factor"] for row in effects} != set(FACTORS):
        raise RuntimeError("Factor summary does not contain the three expected swaps")
    if any(row["pass"] != "True" or int(row["integration_state_exact_steps"]) != 24 for row in parity):
        raise RuntimeError("One or more native/full controls failed exact 24-step parity")
    if int(manifest.get("native_full_control_per_step_state_parity_count", -1)) != 2784:
        raise RuntimeError("Per-step control state-parity total is not 116 × 24")
    action_groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in actions:
        action_groups[(row["case_id"], row["recipient_backbone"], row["branch_factor"])].append(row)
    if len(action_groups) != 232 or any(
        sorted(int(row["branch_step_1based"]) for row in rows) != list(range(1, 25))
        for rows in action_groups.values()
    ):
        raise RuntimeError("Every branch must have one measured row for each of the 24 actions")
    suffixes_by_case: dict[str, set[str]] = defaultdict(set)
    for row in branches:
        if (int(row["action_prefix_executed_steps"]) != 8
                or int(row["common_continuation_executed_steps"]) != 16):
            raise RuntimeError("A branch does not use the locked 8-action prefix plus 16-action continuation")
        suffixes_by_case[row["case_id"]].add(row["common_saved_suffix_sha256"])
    if any(len(suffixes) != 1 for suffixes in suffixes_by_case.values()):
        raise RuntimeError("Saved continuation differs across branches within a case")
    return manifest, branches, actions, parity


def build_case_results(branches: list[dict[str, str]]) -> list[dict[str, object]]:
    by_key = {(row["case_id"], row["recipient_backbone"], row["branch_factor"]): row for row in branches}
    if len(by_key) != 232:
        raise RuntimeError("Duplicate case/recipient/factor branch rows")
    cases = sorted({row["case_id"] for row in branches})
    if len(cases) != 29:
        raise RuntimeError("Expected exactly 29 seed-reset case IDs")
    output = []
    for case in cases:
        metadata = by_key[(case, "GR00T", "native")]
        if metadata["local_native_winner_group"] not in GROUPS:
            raise RuntimeError(f"Unexpected local native group for {case}")
        group = metadata["local_native_winner_group"]
        for recipient in RECIPIENTS:
            gr = by_key[(case, recipient, "native")]
            if (gr["local_native_winner_group"] != group
                    or gr["reset_hash"] != metadata["reset_hash"]
                    or gr["original_winner_560"] != metadata["original_winner_560"]):
                raise RuntimeError(f"Case labels disagree across native controls: {case}")
        native_success = {r: by_key[(case, r, "native")]["primary_s10_by_24"] == "True" for r in RECIPIENTS}
        native_winner = metadata["local_native_winner"]
        if not native_success[native_winner] or native_success["Qwen" if native_winner == "GR00T" else "GR00T"]:
            raise RuntimeError(f"Case is not a native S10 discordance: {case}")
        if metadata["original_560_winner_matches_local_native_winner"] != "True":
            raise RuntimeError(f"Original and local winner differ in selected case: {case}")
        for factor in FACTORS:
            cell = {"case_id": case, "training_seed": metadata["training_seed"],
                    "initial_state_id": metadata["initial_state_id"], "reset_hash": metadata["reset_hash"],
                    "local_native_winner": native_winner,
                    "local_native_winner_group": group, "original_winner_560": metadata["original_winner_560"],
                    "pre_fork_residual_streak": metadata["pre_fork_residual_table_free_donor_contact_streak"],
                    "factor": factor}
            events = {}
            for recipient in RECIPIENTS:
                row = by_key[(case, recipient, factor)]
                if tuple(json.loads(row["changed_channel_names"])) != FACTOR_CHANNELS[factor]:
                    raise RuntimeError(f"Changed-channel set mismatch for {case}/{recipient}/{factor}")
                branch_success = row["primary_s10_by_24"] == "True"
                fresh_success = row["new_postfork_only_s10_by_24"] == "True"
                if branch_success != fresh_success:
                    raise RuntimeError(f"Carry-forward and fresh S10 status differ for {case}/{recipient}/{factor}")
                baseline = native_success[recipient]
                if row["rescue"] != str(not baseline and branch_success) or row["loss"] != str(baseline and not branch_success):
                    raise RuntimeError(f"Rescue/loss flag does not match paired native outcome for {case}/{recipient}/{factor}")
                code = ("R" if branch_success else "F") if not baseline else ("S" if branch_success else "L")
                events[recipient] = {"code": code, "success": branch_success, "rescue": code == "R", "loss": code == "L"}
                cell[f"{recipient}_outcome"] = code
                cell[f"{recipient}_S10"] = branch_success
            cell["reciprocal_transfer"] = any(e["rescue"] for e in events.values()) and any(e["loss"] for e in events.values())
            cell["local_loser_rescued"] = events["Qwen" if native_winner == "GR00T" else "GR00T"]["rescue"]
            cell["local_winner_lost"] = events[native_winner]["loss"]
            output.append(cell)

    # Full donor-action swaps must reverse the paired S10 outcomes on all 29
    # selected native-discordant forks; this is the run's positive control.
    full_rows = [row for row in output if row["factor"] == "full_8_action_swap"]
    if len(full_rows) != 29 or not all(row["reciprocal_transfer"] for row in full_rows):
        raise RuntimeError("Full donor-action swap did not reciprocally transfer all 29 selected outcomes")
    return output


def summarize_directions(case_results: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in case_results:
        grouped[(str(row["local_native_winner_group"]), str(row["factor"]))].append(row)
    output = []
    for group in GROUPS:
        for factor in FACTORS:
            rows = grouped[(group, factor)]
            if not rows:
                raise RuntimeError(f"Missing group/factor cell: {group}/{factor}")
            output.append({
                "local_native_winner_group": group,
                "factor": factor,
                "seed_reset_cases": len(rows),
                "unique_physical_reset_hashes": len({row["reset_hash"] for row in rows}),
                "native_loser_rescues": sum(bool(row["local_loser_rescued"]) for row in rows),
                "native_winner_losses": sum(bool(row["local_winner_lost"]) for row in rows),
                "reciprocal_transfers": sum(bool(row["reciprocal_transfer"]) for row in rows),
            })
    return output


def summarize_rescue_overlap(case_results: list[dict[str, object]]) -> list[dict[str, object]]:
    by_case_factor = {(str(row["case_id"]), str(row["factor"])): row for row in case_results}
    native_cases = [row for row in case_results if row["factor"] == "arm_only"]
    categories = Counter()
    for row in native_cases:
        case, group = str(row["case_id"]), str(row["local_native_winner_group"])
        arm = bool(row["local_loser_rescued"])
        grip = bool(by_case_factor[(case, "gripper_only")]["local_loser_rescued"])
        full = bool(by_case_factor[(case, "full_8_action_swap")]["local_loser_rescued"])
        if not full:
            raise RuntimeError(f"Full swap did not rescue the local native loser in {case}")
        category = ("arm_only" if arm and not grip else "gripper_only" if grip and not arm
                    else "both_components" if arm and grip else "neither_component_full_swap_rescues")
        categories[(group, category)] += 1
    output = []
    for group in GROUPS:
        count = sum(categories[(group, category)] for category in (
            "arm_only", "gripper_only", "both_components", "neither_component_full_swap_rescues"))
        for category in ("arm_only", "gripper_only", "both_components", "neither_component_full_swap_rescues"):
            output.append({"local_native_winner_group": group, "rescue_pattern": category,
                           "case_n": categories[(group, category)], "group_case_n": count})
    expected = {
        ("GR00T only", "arm_only"): 2, ("GR00T only", "gripper_only"): 6,
        ("GR00T only", "both_components"): 8,
        ("GR00T only", "neither_component_full_swap_rescues"): 4,
        ("Qwen only", "arm_only"): 2, ("Qwen only", "gripper_only"): 3,
        ("Qwen only", "both_components"): 4,
        ("Qwen only", "neither_component_full_swap_rescues"): 0,
    }
    if any(categories[key] != value for key, value in expected.items()):
        raise RuntimeError("Joint arm/gripper rescue pattern changed from audited run summary")
    return output


def validate_factor_summary(direction_summary: list[dict[str, object]], manifest_summary: list[dict]) -> None:
    by_factor = {row["branch_factor"]: row for row in manifest_summary}
    for factor in FACTORS:
        cells = [row for row in direction_summary if row["factor"] == factor]
        total = {
            "local_loser_rescued_n": sum(int(row["native_loser_rescues"]) for row in cells),
            "local_winner_lost_n": sum(int(row["native_winner_losses"]) for row in cells),
            "reciprocal_transfer_n": sum(int(row["reciprocal_transfers"]) for row in cells),
        }
        if any(total[name] != int(by_factor[factor][name]) for name in total):
            raise RuntimeError(f"Per-case outcomes do not reconcile with manifest for {factor}")
        group_expected = {
            "GR00T only": ("local_gr00t_only_rescues", "local_gr00t_only_losses"),
            "Qwen only": ("local_qwen_only_rescues", "local_qwen_only_losses"),
        }
        for group, (rescue_key, loss_key) in group_expected.items():
            row = next(item for item in cells if item["local_native_winner_group"] == group)
            if (row["native_loser_rescues"] != int(by_factor[factor][rescue_key])
                    or row["native_winner_losses"] != int(by_factor[factor][loss_key])):
                raise RuntimeError(f"Per-case group counts do not reconcile with manifest for {factor}/{group}")


def draw_plot(case_results: list[dict[str, object]], direction_summary: list[dict[str, object]], path: Path) -> None:
    group_order = GROUPS
    factor_labels = {"arm_only": "Arm-only", "gripper_only": "Gripper-only", "full_8_action_swap": "Full arm + gripper"}
    cmap = ListedColormap([COLORS[code] for code in OUTCOME_CODES])
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 15), constrained_layout=False)
    for row_i, group in enumerate(group_order):
        group_cases = sorted({str(r["case_id"]): r for r in case_results if r["local_native_winner_group"] == group}.values(),
                             key=lambda r: (int(r["training_seed"]), int(r["initial_state_id"])))
        n_cases = len(group_cases)
        for col_i, factor in enumerate(FACTORS):
            ax = axes[row_i, col_i]
            selected = [r for r in case_results if r["local_native_winner_group"] == group and r["factor"] == factor]
            lookup = {str(r["case_id"]): r for r in selected}
            grid = [[OUTCOME_CODES[lookup[str(case["case_id"])][f"{recipient}_outcome"]]
                     for recipient in RECIPIENTS] for case in group_cases]
            ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest")
            for y, case in enumerate(group_cases):
                for x, recipient in enumerate(RECIPIENTS):
                    code = lookup[str(case["case_id"])][f"{recipient}_outcome"]
                    ax.text(x, y, code, ha="center", va="center", fontsize=9,
                            color="white" if code in {"R", "L", "S"} else "#333333", fontweight="bold")
            ax.set_xticks([0, 1], ["GR00T\nrecipient", "Qwen\nrecipient"])
            ax.set_yticks(range(n_cases), [f"S{case['training_seed']} · {case['initial_state_id']}" for case in group_cases])
            if col_i:
                ax.tick_params(axis="y", labelleft=False, left=False)
            else:
                ax.tick_params(axis="y", labelsize=8)
            ax.set_xticks([x - 0.5 for x in range(3)], minor=True)
            ax.set_yticks([y - 0.5 for y in range(n_cases + 1)], minor=True)
            ax.grid(which="minor", color="white", linewidth=1.4)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.set_xlim(-0.5, 1.5)
            row_summary = next(r for r in direction_summary if r["local_native_winner_group"] == group and r["factor"] == factor)
            ax.set_title(
                f"{factor_labels[factor]} · n={n_cases}\n"
                f"native loser rescued {row_summary['native_loser_rescues']}; "
                f"native winner lost {row_summary['native_winner_losses']}", fontsize=10)
            if col_i == 0:
                ax.set_ylabel(f"Local native winner: {group}\nCase (training seed · reset)", fontsize=10)
    legend = [Patch(facecolor=COLORS[code], edgecolor="white", label=label) for code, label in (
        ("R", "R · native loser rescued (failure → S10)"),
        ("L", "L · native winner lost (S10 → failure)"),
        ("S", "S · native success unchanged"),
        ("F", "F · native failure unchanged"),
    )]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2, frameon=False, fontsize=10)
    fig.suptitle(
        "Per-start outcomes after swapping cached donor commands",
        fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.955,
        "Each cell is one recipient at the same archived fork; rows are outcome-selected native S10 disagreements. "
        "The full swap reverses all 29 selected pairs; component swaps do so less often.",
        ha="center", va="top", fontsize=10)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.91, bottom=0.09, hspace=0.14, wspace=0.025)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build() -> Path:
    if OUT.exists():
        prior_manifest = OUT / "visual_manifest.json"
        if not prior_manifest.is_file() or json.loads(prior_manifest.read_text(encoding="utf-8")).get("schema") != "aloha_component_command_swap_analysis_v1":
            raise FileExistsError(f"Refusing to overwrite unrecognized output directory {OUT}")
    manifest, branches, actions, parity = verify_run()
    case_results = build_case_results(branches)
    direction_summary = summarize_directions(case_results)
    overlap = summarize_rescue_overlap(case_results)
    validate_factor_summary(direction_summary, manifest["factor_effect_summary"])
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "per_case_outcomes.csv", case_results)
    write_csv(OUT / "direction_summary.csv", direction_summary)
    write_csv(OUT / "component_rescue_overlap.csv", overlap)
    draw_plot(case_results, direction_summary, OUT / "per_case_component_outcomes.png")

    result_by_factor = {row["branch_factor"]: row for row in manifest["factor_effect_summary"]}
    directions = []
    for factor in FACTORS:
        summary = result_by_factor[factor]
        directions.append(
            f"| {factor.replace('_', ' ')} | {summary['local_loser_rescued_n']}/29 | "
            f"{summary['local_winner_lost_n']}/29 | {summary['reciprocal_transfer_n']}/29 |"
        )
    overlap_table = ["| Local native winner group | Arm-only rescues | Gripper-only rescues | Both rescue | Neither component rescues; full swap rescues |",
                     "|---|---:|---:|---:|---:|"]
    for group in GROUPS:
        lookup = {(r["local_native_winner_group"], r["rescue_pattern"]): r["case_n"] for r in overlap}
        n = sum(lookup[(group, c)] for c in ("arm_only", "gripper_only", "both_components", "neither_component_full_swap_rescues"))
        overlap_table.append(
            f"| {group} (n={n}) | {lookup[(group, 'arm_only')]} | {lookup[(group, 'gripper_only')]} | "
            f"{lookup[(group, 'both_components')]} | {lookup[(group, 'neither_component_full_swap_rescues')]} |"
        )
    residual_cases = {row["case_id"] for row in branches if int(row["pre_fork_residual_table_free_donor_contact_streak"]) > 0}
    report = f"""# ALOHA arm/gripper command-swap result

![Per-start recipient outcomes after component swaps](per_case_component_outcomes.png)

## What the test compared

This is a same-state archived-action replay on **29 seed-reset cases** selected from native 24-action S10 disagreements. They cover **27 distinct physical reset hashes** (the same two starting positions appear under another training seed). The groups are 20 cases where GR00T was the local native S10 winner and 9 where Qwen was the local native winner. All 29 local winners match the original 560-action winner label, but the plot uses the local 24-action label to define rescue and loss.

For each case, both recipients were run with native commands, the full donor arm+gripper swap, arm-only swap (action dimensions 7–12), and gripper-only swap (dimension 13). The first 8 commands were selected from the cached predictions; each branch then used the same 16 archived continuation actions. Dimensions 0–6 stayed with the recipient. No inference or training occurred in this run.

The first 116 native/full controls replayed exactly: all 24 integration-state hashes and contact, table-contact, reward, geometric-lift, and S10 summaries passed. This parity check validates the archived replay for these cases; component branches are then compared under the same saved fork and suffix.

## What changed the pickup outcome

| Swapped commands | Native-losing recipient rescued | Native-winning recipient lost | Both changes in the same case |
|---|---:|---:|---:|
{chr(10).join(directions)}

The whole donor chunk reversed the local S10 outcome on every selected case. Arm-only and gripper-only swaps each rescued some losing recipients, but a single component did not explain every reversal. Gripper-only produced more rescues than arm-only (21 vs. 16), and also more losses of the local winner (13 vs. 8). The result supports a contribution from both movement and gripper commands in this selected replay set; it does not identify a universal one-factor explanation.

The next table asks a narrower question: which component alone rescued the locally losing recipient? The columns partition each local-winner group; “neither” means neither isolated component rescued, while the full arm+gripper swap did.

{chr(10).join(overlap_table)}

For GR00T-native-winning starts, 8/20 were rescued by both isolated components, 2 only by arm, 6 only by gripper, and 4 by neither alone. For Qwen-native-winning starts, the corresponding counts were 4/9, 2, 3, and 0. A rescue does not imply a reciprocal loss in the other recipient on that same start; the separate per-start plot shows both recipient directions.

## Reading the figure

Each row is one case and each column is one command factor. The two cells show what happened to the GR00T and Qwen recipient, starting from the same fork. `R` means the recipient that failed natively now attained S10; `L` means the native winner lost S10; `S` and `F` mean success and failure stayed the same. These are outcome-conditioned cases, so counts describe the selected cases and are not population estimates.

Six starts had a residual table-free donor-contact streak of 1–3 steps at the fork. The run reports both carried-forward and fresh post-fork S10; their Boolean outcomes matched on all 232 branches. This rules out a result that only counts the carried streak, but the forks are pre-S10 rather than universally pre-contact. Interpret this as sustained-pickup behavior around S10, not as an estimate of initial grasp acquisition.

## Relation to earlier archives

The older donor-window follow-up had full and half-window swaps on these 29 local-disagreement cases, but did not separate arm from gripper. The historical 88-pair component-factor archive had arm/gripper factors on a different cohort (88 case/noise pairs, 10 physical reset hashes, with a historical six-discordance subset across five hashes); it is not pooled here. The separate 13-start lift and pre-grasp pilots also used different forks and outcome windows. See the [archive audit](../archive_audit/report.md) for their separate counts and limits.

Two control-parity-verified examples are available: [Qwen-native winner case](../example_clips/s3_start10056_qwen_GR00T_four_branches.gif) and [GR00T-native winner case](../example_clips/s3_start10078_gr00t_Qwen_four_branches.gif). These are illustrative cases, not additional samples.

## Reproduction

Run `python scripts/analysis/plot_aloha_component_command_swap.py`. It verifies the source run manifest and control parity, refreshes its own recognized output, and refuses an unrecognized destination. See `run_v1/README.md` for the exact command-swap protocol.
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    output_manifest = {
        "schema": "aloha_component_command_swap_analysis_v1",
        "status": "complete",
        "source_run_manifest_sha256": sha256(RUN / "run_manifest.json"),
        "source_files": {name: manifest["summary_outputs"][name] for name in (
            "branch_summary.csv", "per_action.csv", "control_parity.csv", "factor_effect_summary.csv")},
        "cases": {"seed_reset": 29, "unique_physical_reset_hashes": 27,
                  "local_GR00T_winner": 20, "local_Qwen_winner": 9,
                  "residual_contact_streak_cases": len(residual_cases),
                  "carry_forward_vs_fresh_s10_mismatches": 0},
        "validation": {"control_parity_pass": len(parity), "exact_per_step_state_parity": 2784,
                       "branches": len(branches), "per_action_rows": len(actions)},
        "outputs": {},
    }
    for filename in ("per_case_outcomes.csv", "direction_summary.csv", "component_rescue_overlap.csv",
                     "per_case_component_outcomes.png", "report.md"):
        file = OUT / filename
        output_manifest["outputs"][filename] = {"size_bytes": file.stat().st_size, "sha256": sha256(file)}
    (OUT / "visual_manifest.json").write_text(json.dumps(output_manifest, indent=2) + "\n", encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
