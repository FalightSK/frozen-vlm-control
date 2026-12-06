"""Summarize paired sustained-pickup outcomes after temporal feature patches."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CONDITIONS = ("native", "roi_contact", "background_contact")
INTERVENTIONS = CONDITIONS[1:]
GROUPS = ("Both", "GR00T_only", "Qwen_only", "Neither")
COMPLETED_STATUSES = {"fresh_s10", "official_success_without_fresh_s10",
                      "cap_400_without_fresh_s10", "terminated_without_fresh_s10"}


def bool_value(value: object) -> bool | None:
    if value is None or pd.isna(value) or str(value).strip().lower() in {"", "na", "nan", "none"}:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "pass", "passed"}:
        return True
    if normalized in {"false", "0", "no", "fail", "failed"}:
        return False
    if normalized.startswith("not_applicable") or normalized.startswith("patched_prefix_"):
        return None
    raise ValueError(f"Cannot parse boolean value {value!r}")


def read_and_validate(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path)
    required = {"case_id", "source_policy", "policy", "reset_hash", "source_group", "split",
                "condition", "fresh_s10", "branch_status", "native_prefix_parity",
                "native_full_rollout_parity", "source_s10_by_400", "official_success"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Branch summary is missing required columns: {missing}")
    frame["fresh_s10_parsed"] = frame["fresh_s10"].map(bool_value)
    frame["native_prefix_parity_parsed"] = frame["native_prefix_parity"].map(bool_value)
    frame["native_full_rollout_parity_parsed"] = frame["native_full_rollout_parity"].map(bool_value)
    frame["source_s10_by_400_parsed"] = frame["source_s10_by_400"].map(bool_value)
    frame["official_success_parsed"] = frame["official_success"].map(bool_value)

    expected_conditions = set(CONDITIONS)
    paths = []
    exclusions = {"missing_or_incomplete_condition": 0, "native_incomplete_or_prefix_parity_failed": 0,
                  "native_full_rollout_parity_failed": 0, "missing_native_outcome": 0,
                  "native_outcome_differs_from_source": 0, "invalid_intervention_outcome": 0}
    for key, rows in frame.groupby(["case_id", "source_policy", "policy", "reset_hash",
                                    "source_group", "split"], dropna=False, sort=False):
        condition_rows = {str(row.condition): row for row in rows.itertuples(index=False)}
        if len(condition_rows) != len(rows) or set(condition_rows) != expected_conditions:
            exclusions["missing_or_incomplete_condition"] += 1
            continue
        native = condition_rows["native"]
        native_status = str(native.branch_status).lower()
        if native_status not in COMPLETED_STATUSES or native.native_prefix_parity_parsed is not True:
            exclusions["native_incomplete_or_prefix_parity_failed"] += 1
            continue
        if "branch_actions_executed" in frame.columns:
            native_count = pd.to_numeric(pd.Series([native.branch_actions_executed]), errors="coerce").iloc[0]
            if pd.isna(native_count) or native_count < 1:
                exclusions["missing_native_outcome"] += 1
                continue
        if native.native_full_rollout_parity_parsed is not True:
            exclusions["native_full_rollout_parity_failed"] += 1
            continue
        baseline = native.fresh_s10_parsed
        if baseline is None:
            exclusions["missing_native_outcome"] += 1
            continue
        if native.source_s10_by_400_parsed is None:
            exclusions["missing_native_outcome"] += 1
            continue
        if baseline != native.source_s10_by_400_parsed:
            exclusions["native_outcome_differs_from_source"] += 1
            continue
        for condition in INTERVENTIONS:
            row = condition_rows[condition]
            if str(row.branch_status).lower() not in COMPLETED_STATUSES or row.fresh_s10_parsed is None:
                exclusions["invalid_intervention_outcome"] += 1
                break
            if "branch_actions_executed" in frame.columns:
                action_count = pd.to_numeric(pd.Series([row.branch_actions_executed]), errors="coerce").iloc[0]
                if pd.isna(action_count) or action_count < 1:
                    exclusions["invalid_intervention_outcome"] += 1
                    break
        else:
            paths.append({
                "case_id": key[0], "source_policy": key[1], "policy": key[2],
                "reset_hash": key[3], "source_group": key[4], "split": key[5],
                "native_s10": baseline,
                "native_official_success": native.official_success_parsed,
                **{f"{condition}_s10": condition_rows[condition].fresh_s10_parsed
                   for condition in INTERVENTIONS},
                **{f"{condition}_official_success": condition_rows[condition].official_success_parsed
                   for condition in INTERVENTIONS},
                **{f"{condition}_s10_action": pd.to_numeric(
                       pd.Series([condition_rows[condition].first_fresh_s10_action]),
                       errors="coerce").iloc[0] if hasattr(condition_rows[condition], "first_fresh_s10_action")
                   else float("nan") for condition in CONDITIONS},
                "native_s10_action": pd.to_numeric(
                    pd.Series([native.first_fresh_s10_action]), errors="coerce").iloc[0]
                    if hasattr(native, "first_fresh_s10_action") else float("nan"),
            })

    if not paths:
        raise ValueError("No complete three-condition paths passed the native-prefix parity gate")
    result = pd.DataFrame(paths)
    if not result["policy"].eq(result["source_policy"]).all():
        raise ValueError("The branch data must use each source path's own policy for this summary")
    return result, exclusions


def make_summaries(paths: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    transitions = []
    for intervention in INTERVENTIONS:
        patched_col = f"{intervention}_s10"
        for row in paths.itertuples(index=False):
            baseline = bool(row.native_s10)
            patched = bool(getattr(row, patched_col))
            transitions.append({**row._asdict(), "condition": intervention,
                                "transition": ("both_success" if baseline and patched else
                                               "gained" if not baseline and patched else
                                               "lost" if baseline and not patched else "both_failed")})
    detailed = pd.DataFrame(transitions)
    grouped = (detailed.groupby(["policy", "source_group", "split", "condition", "transition"],
                                dropna=False)
               .agg(paths=("case_id", "nunique"), physical_resets=("reset_hash", "nunique"))
               .reset_index())
    endpoint_changes = []
    for (policy, group, split, condition), block in detailed.groupby(
            ["policy", "source_group", "split", "condition"]):
        gained = int((block.transition == "gained").sum())
        lost = int((block.transition == "lost").sum())
        endpoint_changes.append({"policy": policy, "source_group": group, "split": split,
                                 "condition": condition, "paths": block.case_id.nunique(),
                                 "physical_resets": block.reset_hash.nunique(),
                                 "gained_s10": gained, "lost_s10": lost,
                                 "net_s10_change": gained - lost})
    endpoint_changes = pd.DataFrame(endpoint_changes)
    compared = endpoint_changes.pivot(index=["policy", "source_group", "split"],
                                      columns="condition", values="net_s10_change").reset_index()
    if "roi_contact" not in compared or "background_contact" not in compared:
        raise ValueError("Both feature-region and background conditions are needed for paired comparison")
    compared["roi_minus_background_net_s10"] = compared["roi_contact"] - compared["background_contact"]
    metrics = []
    for row in paths.itertuples(index=False):
        for condition in CONDITIONS:
            succeeded = bool(row.native_s10) if condition == "native" else bool(getattr(row, f"{condition}_s10"))
            official = (row.native_official_success if condition == "native" else
                        getattr(row, f"{condition}_official_success"))
            action = getattr(row, f"{condition}_s10_action")
            metrics.append({"case_id": row.case_id, "policy": row.policy, "reset_hash": row.reset_hash,
                            "source_group": row.source_group, "split": row.split,
                            "condition": condition, "fresh_s10": succeeded,
                            "official_success": official, "official_success_without_s10": bool(official) and not succeeded,
                            "first_s10_action": action})
    branch_metrics = pd.DataFrame(metrics)
    endpoint_table = (branch_metrics.groupby(["policy", "source_group", "split", "condition"])
                      .agg(paths=("case_id", "nunique"), physical_resets=("reset_hash", "nunique"),
                           fresh_s10=("fresh_s10", "sum"), official_success=("official_success", "sum"),
                           official_success_without_s10=("official_success_without_s10", "sum"))
                      .reset_index())

    timing_rows = []
    for condition in INTERVENTIONS:
        for row in paths.itertuples(index=False):
            patched_success = bool(getattr(row, f"{condition}_s10"))
            if bool(row.native_s10) and patched_success:
                native_action = row.native_s10_action
                patched_action = getattr(row, f"{condition}_s10_action")
                if pd.notna(native_action) and pd.notna(patched_action):
                    timing_rows.append({"case_id": row.case_id, "policy": row.policy,
                                       "reset_hash": row.reset_hash, "source_group": row.source_group,
                                       "split": row.split, "condition": condition,
                                       "timing_shift_actions": int(patched_action) - int(native_action)})
    timing = pd.DataFrame(timing_rows)
    if not timing.empty:
        timing["timing"] = timing.timing_shift_actions.map(
            lambda value: "earlier" if value < 0 else "later" if value > 0 else "same")
        timing_summary = (timing.groupby(["policy", "source_group", "split", "condition", "timing"])
                          .agg(paths=("case_id", "nunique"), physical_resets=("reset_hash", "nunique"),
                               median_shift_actions=("timing_shift_actions", "median"))
                          .reset_index())
    else:
        timing_summary = pd.DataFrame(columns=["policy", "source_group", "split", "condition", "timing",
                                               "paths", "physical_resets", "median_shift_actions"])
    return detailed, grouped, endpoint_table, timing_summary, compared


def write_plot(detailed: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    colors = {"gained": "#27845c", "lost": "#c34242"}
    labels = {"Both": "Both", "GR00T_only": "GR00T only",
              "Qwen_only": "Qwen only", "Neither": "Neither"}
    for model, axis_row in zip(("GR00T", "Qwen"), axes):
        for intervention, axis in zip(INTERVENTIONS, axis_row):
            subset = detailed[(detailed.policy == model) & (detailed.condition == intervention)]
            gains, losses, sizes = [], [], []
            for group in GROUPS:
                group_rows = subset[subset.source_group == group]
                gains.append(int((group_rows.transition == "gained").sum()))
                losses.append(int((group_rows.transition == "lost").sum()))
                sizes.append(group_rows.case_id.nunique())
            positions = range(len(GROUPS))
            axis.bar(positions, gains, color=colors["gained"], label="Gained S10")
            axis.bar(positions, [-value for value in losses], color=colors["lost"], label="Lost S10")
            upper = max(1.25, max(gains, default=0) + .55)
            lower = -max(1.25, max(losses, default=0) + .55)
            for x, gain, loss, size in zip(positions, gains, losses, sizes):
                axis.text(x, gain + .08, f"+{gain} / −{loss}\nn={size}",
                          ha="center", va="bottom", fontsize=8)
            axis.axhline(0, color="#333333", linewidth=.8)
            axis.set_xticks(list(positions), [labels[group] for group in GROUPS])
            patch_label = "cube and gripper" if intervention == "roi_contact" else "background"
            axis.set_title(f"{model}: {patch_label}", fontsize=11)
            axis.set_ylim(lower, upper)
            axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Starts changed from native outcome")
    axes[1, 0].set_ylabel("Starts changed from native outcome")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("Did the patch change sustained pickup? Green = gained, red = lost", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch_csv", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("tmp/aloha_temporal_feature_patch/branches"))
    args = parser.parse_args()
    paths, exclusions = read_and_validate(args.branch_csv)
    detailed, grouped, endpoints, timing, roi_background = make_summaries(paths)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(args.output_dir / "paired_transitions.csv", index=False)
    grouped.to_csv(args.output_dir / "transition_counts.csv", index=False)
    endpoints.to_csv(args.output_dir / "endpoint_counts.csv", index=False)
    timing.to_csv(args.output_dir / "s10_timing_shifts.csv", index=False)
    roi_background.to_csv(args.output_dir / "roi_vs_background_net_s10.csv", index=False)
    write_plot(detailed, args.output_dir / "sustained_pickup_transitions.png")
    report = ["# ALOHA temporal patch branch outcomes", "",
              f"Eligible source paths with all three conditions, an executed branch, valid native-prefix parity, and native replay parity through the saved S10 endpoint or saved trace end: **{len(paths)}**.",
              f"Distinct physical reset hashes represented: **{paths.reset_hash.nunique()}**.",
              "Each path compares its native closed-loop branch with the same policy after an ROI or background command patch. The source groups are inherited labels from the 560-action benchmark. Branch evaluation is capped at 400 actions to match the archived replay cohort. A native branch is checked action by action through its first S10 event or through the saved trace end if it does not reach S10.",
              "The plot shows changes from that path's native fresh S10 result. A gain means the patched branch reached fresh S10 while native did not. A loss means native reached it and the patched branch did not.", "",
              "## Excluded source paths", "",
              "| Reason | Count |", "|---|---:|"]
    report.extend(f"| {reason.replace('_', ' ')} | {count} |" for reason, count in exclusions.items())
    report += ["", "## Paired transition counts", "",
               "See `transition_counts.csv` for policy, original outcome group, split, and condition counts. `paths` counts seed-reset source paths. `physical_resets` counts unique reset hashes within each row. Repeated paths from one physical reset are not independent starts.", "",
               "See `endpoint_counts.csv` for fresh S10 and official success totals. Official success without fresh S10 is listed separately. `s10_timing_shifts.csv` compares action indices only where both native and patched branches reached fresh S10.", "",
               "`roi_vs_background_net_s10.csv` compares the number of gains minus losses against native for the pickup-region patch and the background patch. This is an observed count comparison on the tested paths, not a statistical causal estimate.", "",
               "## Interpretation limit", "",
               "A changed pickup outcome on a patched branch shows that the synthetic feature patch affected that rollout under the tested policy, starts, noise, and horizon. It does not by itself establish that this response explains the benchmark advantage across all starts."]
    (args.output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
