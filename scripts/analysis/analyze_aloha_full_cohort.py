"""Account for the full matched epoch-250 ALOHA held-out cohort."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "analysis" / "aloha_full_cohort"
STUDY = "aloha_progression_250_v1"
PLAN = "415a08a2c6f2"
SEEDS = (3, 4, 5)
MODELS = (("GR00T", "exp05"), ("Qwen", "exp06"))
STRATA = ("both_S10", "GR00T_only_S10", "Qwen_only_S10", "neither_S10")
R4_OUTCOMES = ("both_R4", "GR00T_only_R4", "Qwen_only_R4", "neither_R4")
REPLAN_HORIZON = 8
EXPECTED_S10_STRATA = {
    3: {"both_S10": 69, "GR00T_only_S10": 57, "Qwen_only_S10": 15, "neither_S10": 59},
    4: {"both_S10": 59, "GR00T_only_S10": 65, "Qwen_only_S10": 23, "neither_S10": 53},
    5: {"both_S10": 92, "GR00T_only_S10": 65, "Qwen_only_S10": 23, "neither_S10": 20},
}
EXPECTED_R4_BY_SEED = {3: {"GR00T": 99, "Qwen": 69},
                       4: {"GR00T": 85, "Qwen": 36},
                       5: {"GR00T": 129, "Qwen": 67}}
EXPECTED_OVERALL_STRATUM_DELTA = {
    "both_S10": 38, "GR00T_only_S10": 133,
    "Qwen_only_S10": -30, "neither_S10": 0,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def has_s10(event: dict) -> bool:
    return bool(event["sustained_pickup_10_confirmation_step"])


def s10_stratum(groot_s10: bool, qwen_s10: bool) -> str:
    if groot_s10 and qwen_s10:
        return "both_S10"
    if groot_s10:
        return "GR00T_only_S10"
    if qwen_s10:
        return "Qwen_only_S10"
    return "neither_S10"


def r4_pair_outcome(groot_r4: bool, qwen_r4: bool) -> str:
    if groot_r4 and qwen_r4:
        return "both_R4"
    if groot_r4:
        return "GR00T_only_R4"
    if qwen_r4:
        return "Qwen_only_R4"
    return "neither_R4"


def r4_timing_class(s10_step: int | None, r4_step: int | None) -> str:
    if r4_step is None:
        return "no_R4_through_400"
    if s10_step is None:
        return "R4_without_S10"
    if r4_step < s10_step:
        return "R4_before_S10_confirmation"
    if r4_step == s10_step:
        return "R4_on_S10_confirmation"
    return "R4_after_S10_confirmation"


def first_step_from_reward(rewards: np.ndarray, value: int) -> int | None:
    found = np.flatnonzero(np.asarray(rewards) == value)
    return int(found[0]) + 1 if len(found) else None


def first_reward_1_or_2_step(rewards: np.ndarray) -> int | None:
    """First saved reward that signals donor contact (R1/R2); replay still verifies contact."""
    found = np.flatnonzero(np.isin(np.asarray(rewards), (1, 2)))
    return int(found[0]) + 1 if len(found) else None


def r2_step_from_event(event: dict) -> int | None:
    return int(event["first_r2_step"]) if event["first_r2_step"] else None


def native_query_before_event(event_step: int) -> int:
    """1-based action at whose observation the chunk containing event is queried."""
    if event_step < 1:
        raise ValueError("Action event steps are 1-based and must be positive")
    return 1 + REPLAN_HORIZON * ((event_step - 1) // REPLAN_HORIZON)


def load_verified_cohort():
    sys.path.insert(0, str(ROOT))
    from scripts.analysis.analyze_aloha_handover import (
        OUT as HANDOVER_OUT, SEEDS as SOURCE_SEEDS, MODELS as SOURCE_MODELS,
        read_replay_tables,
    )
    from scripts.analysis.run_aloha_equal_pickup_time import record_and_trace

    if tuple(SOURCE_SEEDS) != SEEDS or tuple((m, e) for m, e, _ in SOURCE_MODELS) != MODELS:
        raise ValueError("Upstream handover source configuration changed")
    events, validations, _, upstream_inputs = read_replay_tables()
    if len(events) != 1200 or len(validations) != 1200:
        raise ValueError("Expected all 1,200 saved episodes and validations")
    event_by_key = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                    for r in events}
    validation_by_key = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                         for r in validations}
    if len(event_by_key) != 1200 or len(validation_by_key) != 1200:
        raise ValueError("Duplicate saved event or validation key")
    if any(r["replay_status"] != "passed" for r in validations):
        raise ValueError("One or more saved trajectory replays failed validation")

    records, checkpoints, traces, results = {}, {}, {}, {}
    inputs = {r["path"]: {"size_bytes": r["size_bytes"], "sha256": r["sha256"]}
              for r in upstream_inputs}
    protocol_ids = set()
    base = ROOT / "asset" / "durable" / "aloha"
    for seed in SEEDS:
        for model, exp in MODELS:
            record, checkpoint, trace = record_and_trace(seed, exp)
            if (record.get("study_id") != STUDY or not str(record.get("plan_id", "")).startswith(PLAN)
                    or int(record.get("training_seed", -1)) != seed
                    or int(record.get("checkpoint_epoch", -1)) != 250
                    or int(record.get("n_episodes", -1)) != 200
                    or int(record.get("configuration", {}).get("sim_max_steps", -1)) != 400):
                raise ValueError(f"Unexpected final-test record metadata: {model}/seed{seed}")
            protocol_ids.add(record["protocol_id"])
            episodes = record["episodes"]
            if len(episodes) != 200:
                raise ValueError(f"Expected 200 final-test episodes: {model}/seed{seed}")
            if len({int(ep["initial_state_id"]) for ep in episodes}) != 200:
                raise ValueError(f"Duplicate reset ID: {model}/seed{seed}")
            success_n = sum(bool(ep["is_success"]) for ep in episodes)
            if abs(float(record["success_rate"]) - success_n / 200) > 1e-12:
                raise ValueError(f"Official result success rate disagrees with episodes: {model}/seed{seed}")
            records[(seed, model)] = {int(ep["initial_state_id"]): ep for ep in episodes}
            checkpoints[(seed, model)] = checkpoint
            traces[(seed, model)] = trace
            result_path = (base / "evaluation_results" / STUDY / PLAN / "aloha" / exp
                           / f"seed_{seed:03d}" / "final_test.json")
            results[(seed, model)] = result_path
            for path in (result_path, checkpoint, trace):
                inputs[path.relative_to(ROOT).as_posix()] = {
                    "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    if len(protocol_ids) != 1:
        raise ValueError(f"Final-test heads do not share one protocol: {protocol_ids}")

    # Reward 1 is first donor-finger/cube contact; reward 2 is donor contact
    # with the cube off the table. Keep the per-path reward-derived event for
    # the frozen pre-contact selector, and cross-check its R2 against the event table.
    donor_contact_steps = {}
    for seed in SEEDS:
        for model, _ in MODELS:
            with np.load(traces[(seed, model)], allow_pickle=False) as trace_archive:
                ordered_ids = [int(value) for value in trace_archive["initial_state_ids"]]
                expected_ids = [int(ep["initial_state_id"])
                                for ep in json.loads(results[(seed, model)].read_text(
                                    encoding="utf-8"))["episodes"]]
                if ordered_ids != expected_ids:
                    raise ValueError(f"Trajectory/result episode order mismatch: {seed}/{model}")
                for ep_index, start in enumerate(ordered_ids):
                    rewards = trace_archive[f"ep{ep_index:04d}_reward"]
                    contact_step = first_reward_1_or_2_step(rewards)
                    r2_step = first_step_from_reward(rewards, 2)
                    event = event_by_key[(seed, start, model)]
                    if r2_step != r2_step_from_event(event):
                        raise ValueError(f"Reward trace/R2 mismatch at {seed}/{start}/{model}")
                    donor_contact_steps[(seed, start, model)] = contact_step

    pair_rows, episode_rows = [], []
    for seed in SEEDS:
        groot_ids = set(records[(seed, "GR00T")])
        qwen_ids = set(records[(seed, "Qwen")])
        if groot_ids != qwen_ids or len(groot_ids) != 200:
            raise ValueError(f"Unmatched held-out reset IDs for seed {seed}")
        for start in sorted(groot_ids):
            groot_ep = records[(seed, "GR00T")][start]
            qwen_ep = records[(seed, "Qwen")][start]
            for field in ("environment_seed", "policy_sampling_seed", "initial_state_sha256",
                          "initial_observation_sha256"):
                if groot_ep[field] != qwen_ep[field]:
                    raise ValueError(f"Matched reset mismatch at {seed}/{start}: {field}")
            source = {}
            for model in ("GR00T", "Qwen"):
                event = event_by_key[(seed, start, model)]
                validation = validation_by_key[(seed, start, model)]
                ep = records[(seed, model)][start]
                official_success = bool(ep["is_success"])
                r4 = bool(event["r4_observed"])
                if (official_success != r4 or bool(event["episode_success"]) != official_success):
                    raise ValueError(f"Official success/R4 mismatch at {seed}/{start}/{model}")
                r4_step = int(event["first_r4_step"]) if event["first_r4_step"] else None
                s10_step = (int(event["sustained_pickup_10_confirmation_step"])
                            if event["sustained_pickup_10_confirmation_step"] else None)
                # R1 already means donor-finger/cube contact; R2 adds off-table.
                donor_contact_step = donor_contact_steps[(seed, start, model)]
                if r4 and (r4_step != int(ep["steps"]) or int(ep["final_reward"]) != 4
                           or int(ep["max_reward"]) != 4
                           or event["receiver_contact_at_r4"] is not True
                           or event["table_contact_at_r4"] is not False):
                    raise ValueError(f"R4 terminal/contact mismatch at {seed}/{start}/{model}")
                if not r4 and int(ep["steps"]) != 400:
                    raise ValueError(f"Non-R4 episode did not reach 400-step horizon: {seed}/{start}/{model}")
                source[model] = event
                episode_rows.append({
                    "training_seed": seed, "initial_state_id": start, "backbone": model,
                    "pair_s10_stratum": "", "s10_reached": s10_step is not None,
                    "s10_onset_step": event["sustained_pickup_10_onset_step"] or "",
                    "s10_confirmation_step": s10_step or "",
                    "first_r2_step": event["first_r2_step"] or "",
                    "first_reward_1_or_2_step": donor_contact_step or "",
                    "official_json_success": official_success, "official_r4": r4,
                    "first_r4_step": r4_step or "",
                    "r4_timing_class": r4_timing_class(s10_step, r4_step),
                    "r4_elapsed_after_s10_steps": (r4_step - s10_step
                                                    if r4_step is not None and s10_step is not None else ""),
                    "episode_steps": int(ep["steps"]),
                    "reset_state_sha256": ep["initial_state_sha256"],
                    "reset_image_sha256": ep["initial_observation_sha256"],
                    "environment_seed": ep["environment_seed"],
                    "policy_sampling_seed": ep["policy_sampling_seed"],
                    "replay_status": validation["replay_status"],
                    "reset_and_image_hashes_match": validation["reset_and_initial_image_hashes_match"],
                    "every_saved_state_reward_matches": validation["saved_state_and_reward_match_every_step"],
                    "scored_contacts_match_reward": validation["scored_contacts_match_reward_every_step"],
                })
            stratum = s10_stratum(has_s10(source["GR00T"]), has_s10(source["Qwen"]))
            outcome = r4_pair_outcome(bool(source["GR00T"]["r4_observed"]),
                                      bool(source["Qwen"]["r4_observed"]))
            pair_rows.append({
                "training_seed": seed, "initial_state_id": start,
                "s10_stratum": stratum, "paired_r4_outcome": outcome,
                "groot_s10_confirmation_step": source["GR00T"]["sustained_pickup_10_confirmation_step"] or "",
                "qwen_s10_confirmation_step": source["Qwen"]["sustained_pickup_10_confirmation_step"] or "",
                "groot_first_r2_step": source["GR00T"]["first_r2_step"] or "",
                "qwen_first_r2_step": source["Qwen"]["first_r2_step"] or "",
                "groot_first_reward_1_or_2_step": donor_contact_steps[(seed, start, "GR00T")] or "",
                "qwen_first_reward_1_or_2_step": donor_contact_steps[(seed, start, "Qwen")] or "",
                "groot_r4_step": source["GR00T"]["first_r4_step"] or "",
                "qwen_r4_step": source["Qwen"]["first_r4_step"] or "",
            })
            for row in episode_rows[-2:]:
                row["pair_s10_stratum"] = stratum

    if len(pair_rows) != 600 or len(episode_rows) != 1200:
        raise ValueError("The paired full cohort must contain 600 starts and 1,200 paths")
    for seed in SEEDS:
        seed_pairs = [r for r in pair_rows if r["training_seed"] == seed]
        strata = Counter(r["s10_stratum"] for r in seed_pairs)
        if dict(strata) != EXPECTED_S10_STRATA[seed]:
            raise ValueError(f"Unexpected S10 stratum counts for seed {seed}: {dict(strata)}")
        for model in ("GR00T", "Qwen"):
            success_n = sum(bool(records[(seed, model)][start]["is_success"])
                            for start in records[(seed, model)])
            if success_n != EXPECTED_R4_BY_SEED[seed][model]:
                raise ValueError(f"Unexpected official R4 count for {model}/seed{seed}: {success_n}")
    return pair_rows, episode_rows, records, checkpoints, traces, results, inputs, HANDOVER_OUT


def summarize_strata(pair_rows: list[dict], seed: int | None) -> list[dict]:
    subset = [r for r in pair_rows if seed is None or int(r["training_seed"]) == seed]
    total_denominator = 600
    seed_denominator = len(subset)
    rows = []
    for stratum in STRATA:
        group = [r for r in subset if r["s10_stratum"] == stratum]
        outcomes = Counter(r["paired_r4_outcome"] for r in group)
        g_r4 = sum(r["paired_r4_outcome"] in ("both_R4", "GR00T_only_R4") for r in group)
        q_r4 = sum(r["paired_r4_outcome"] in ("both_R4", "Qwen_only_R4") for r in group)
        delta = g_r4 - q_r4
        rows.append({
            "training_seed": "all" if seed is None else seed,
            "s10_pair_stratum": stratum, "matched_starts_n": len(group),
            "both_R4_pairs": outcomes["both_R4"],
            "GR00T_only_R4_pairs": outcomes["GR00T_only_R4"],
            "Qwen_only_R4_pairs": outcomes["Qwen_only_R4"],
            "neither_R4_pairs": outcomes["neither_R4"],
            "GR00T_official_R4_n": g_r4, "Qwen_official_R4_n": q_r4,
            "R4_gap_count_GR00T_minus_Qwen": delta,
            "within_stratum_R4_gap_pp": (100 * delta / len(group) if group else ""),
            "contribution_to_full_cohort_gap_pp": 100 * delta / total_denominator,
            "contribution_to_seed_gap_pp": (100 * delta / seed_denominator if seed is not None else ""),
        })
    if sum(int(r["matched_starts_n"]) for r in rows) != seed_denominator:
        raise ValueError("S10 strata do not partition the selected cohort")
    return rows


def summarize_timing(episode_rows: list[dict]) -> list[dict]:
    rows = []
    for seed in SEEDS:
        for model, _ in MODELS:
            subset = [r for r in episode_rows if int(r["training_seed"]) == seed
                      and r["backbone"] == model]
            categories = Counter(r["r4_timing_class"] for r in subset)
            no_s10_no_r4 = sum(not r["s10_reached"] and not r["official_r4"] for r in subset)
            s10_no_r4 = sum(r["s10_reached"] and not r["official_r4"] for r in subset)
            steps = [int(r["first_r4_step"]) for r in subset if r["official_r4"]]
            rows.append({
                "training_seed": seed, "backbone": model, "episode_denominator": len(subset),
                "S10_n": sum(bool(r["s10_reached"]) for r in subset),
                "no_S10_n": sum(not bool(r["s10_reached"]) for r in subset),
                "R4_n": sum(bool(r["official_r4"]) for r in subset),
                "R4_without_S10_n": categories["R4_without_S10"],
                "R4_before_S10_confirmation_n": categories["R4_before_S10_confirmation"],
                "R4_on_S10_confirmation_n": categories["R4_on_S10_confirmation"],
                "R4_after_S10_confirmation_n": categories["R4_after_S10_confirmation"],
                "no_R4_through_400_n": categories["no_R4_through_400"],
                "no_S10_and_no_R4_n": no_s10_no_r4,
                "S10_but_no_R4_n": s10_no_r4,
                "median_absolute_R4_step": float(np.median(steps)) if steps else "",
            })
    return rows


def select_precontact_probe_cases(pair_rows: list[dict], episode_rows: list[dict]) -> list[dict]:
    """Lock lowest-ID discordant R4/S10 start per seed/direction before first R1/R2."""
    episodes = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                for r in episode_rows}
    selected = []
    field_prefix = {"GR00T": "groot", "Qwen": "qwen"}
    for seed in SEEDS:
        for winner in ("GR00T", "Qwen"):
            stratum = f"{winner}_only_S10"
            outcome = f"{winner}_only_R4"
            candidates = []
            for pair in pair_rows:
                if (int(pair["training_seed"]) != seed or pair["s10_stratum"] != stratum
                        or pair["paired_r4_outcome"] != outcome):
                    continue
                start = int(pair["initial_state_id"])
                g, q = episodes[(seed, start, "GR00T")], episodes[(seed, start, "Qwen")]
                if g["replay_status"] != "passed" or q["replay_status"] != "passed":
                    continue
                winner_prefix = field_prefix[winner]
                contact_steps = [int(pair[f"{field_prefix[model]}_first_reward_1_or_2_step"])
                            for model in ("GR00T", "Qwen")
                            if pair[f"{field_prefix[model]}_first_reward_1_or_2_step"] != ""]
                if not contact_steps or pair[f"{winner_prefix}_first_reward_1_or_2_step"] == "":
                    continue
                first_contact = min(contact_steps)
                query_step = native_query_before_event(first_contact)
                if query_step > first_contact:
                    raise ValueError("Native query must precede or equal the first donor-contact action")
                if int(g["episode_steps"]) < query_step or int(q["episode_steps"]) < query_step:
                    continue
                candidates.append((start, pair, first_contact, query_step))
            if not candidates:
                continue
            start, pair, first_contact, query_step = min(candidates, key=lambda r: r[0])
            selected.append({
                "training_seed": seed, "winner_direction": f"{winner}_only_R4",
                "s10_pair_stratum": stratum, "paired_r4_outcome": outcome,
                "initial_state_id": start, "eligible_start_count": len(candidates),
                "groot_first_reward_1_or_2_step": pair["groot_first_reward_1_or_2_step"],
                "qwen_first_reward_1_or_2_step": pair["qwen_first_reward_1_or_2_step"],
                "query_action_step_before_first_paired_reward_1_or_2": query_step,
                "first_reward_1_or_2_action_step_across_pair": first_contact,
                "selection_rule": "lowest initial_state_id per seed and R4 winner, where same model is S10-only and R4-only; both replays pass; query at native 8-action boundary before earliest saved R1/R2 reward",
                "source_inputs": "capture each model's own archived state/image at this action index; cross-evaluate both native heads on each exact input",
            })
    if len(selected) != 6:
        raise ValueError(f"Expected one eligible pre-contact start per seed and win direction, got {len(selected)}")
    return selected


def write_decomposition_plot(overall: list[dict], per_seed: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    outcomes = ("both_R4_pairs", "GR00T_only_R4_pairs", "Qwen_only_R4_pairs", "neither_R4_pairs")
    labels = ("Both R4", "GR00T-only R4", "Qwen-only R4", "Neither R4")
    colors = ("#777777", "#2878a8", "#d17b2e", "#c9cdd1")
    fig = plt.figure(figsize=(13, 8.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=(2.1, 1.0))
    ax = fig.add_subplot(grid[0])
    x = np.arange(len(overall))
    bottoms = np.zeros(len(overall), dtype=float)
    for field, label, color in zip(outcomes, labels, colors):
        values = np.asarray([int(r[field]) for r in overall])
        ax.bar(x, values, bottom=bottoms, color=color, edgecolor="white", linewidth=0.5,
               label=label)
        bottoms += values
    ticks = [f"{r['s10_pair_stratum'].replace('_', ' ')}\nn={r['matched_starts_n']}\n"
             f"ΔR4 {int(r['R4_gap_count_GR00T_minus_Qwen']):+d} "
             f"({float(r['contribution_to_full_cohort_gap_pp']):+.1f} pp)" for r in overall]
    ax.set_xticks(x, ticks)
    ax.set_ylabel("Matched starts")
    ax.set_title("Paired official R4 outcomes within the full-cohort S10 strata")
    ax.legend(ncols=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    matrix_ax = fig.add_subplot(grid[1])
    matrix = np.asarray([
        [int(next(r for r in per_seed if int(r["training_seed"]) == seed
                            and r["s10_pair_stratum"] == group)["R4_gap_count_GR00T_minus_Qwen"])
         for group in STRATA]
        for seed in SEEDS
    ])
    limit = max(1, int(np.max(np.abs(matrix))))
    image = matrix_ax.imshow(matrix, cmap="RdBu", norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit),
                             aspect="auto")
    matrix_ax.set_yticks(range(len(SEEDS)), [f"Seed {s}" for s in SEEDS])
    matrix_ax.set_xticks(range(len(STRATA)), [s.replace("_", " ") for s in STRATA])
    for yi in range(len(SEEDS)):
        for xi in range(len(STRATA)):
            matrix_ax.text(xi, yi, f"{matrix[yi, xi]:+d}", ha="center", va="center",
                           color="white" if abs(matrix[yi, xi]) > limit * 0.52 else "black",
                           fontweight="bold")
    matrix_ax.set_title("Signed R4 count difference by seed and stratum (GR00T − Qwen)")
    fig.colorbar(image, ax=matrix_ax, label="R4 count difference", fraction=0.035, pad=0.02)
    matrix_ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("ALOHA epoch-250 full held-out cohort: S10 stage and official success", fontsize=15)
    fig.savefig(OUT / "strata_r4_decomposition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_timing_plot(episode_rows: list[dict], timing_rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    steps = np.arange(1, 401)
    colors = {"GR00T": "#2878a8", "Qwen": "#d17b2e"}
    for ax, seed in zip(axes, SEEDS):
        for model, _ in MODELS:
            rows = [r for r in episode_rows if int(r["training_seed"]) == seed
                    and r["backbone"] == model]
            event_steps = np.asarray([int(r["first_r4_step"]) for r in rows if r["official_r4"]], dtype=int)
            cumulative = np.searchsorted(np.sort(event_steps), steps, side="right") / 200 * 100
            ax.step(steps, cumulative, where="post", color=colors[model], linewidth=2,
                    label=model)
        rows = {r["backbone"]: r for r in timing_rows if int(r["training_seed"]) == seed}
        pre = sum(int(rows[model]["R4_without_S10_n"])
                  + int(rows[model]["R4_before_S10_confirmation_n"])
                  + int(rows[model]["R4_on_S10_confirmation_n"])
                  for model in rows)
        nos10 = ", ".join(f"{m} {rows[m]['no_S10_n']}" for m, _ in MODELS)
        ax.set_title(f"Seed {seed}; n=200/head\nR4 without/before/on S10: {pre}; no S10 (G/Q): "
                     f"{rows['GR00T']['no_S10_n']}/{rows['Qwen']['no_S10_n']}")
        ax.set_xlim(1, 400)
        ax.set_ylim(0, 70)
        ax.set_xlabel("Absolute action step")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cumulative R4 starts (% of all 200)")
    axes[-1].legend(frameon=False)
    fig.suptitle("Official R4 timing across every held-out start", fontsize=15)
    fig.text(0.5, -0.02,
             "Non-R4 paths, including non-pickups, stay in the denominator through step 400; early R4 is included and counted separately.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(OUT / "r4_cumulative_timing_full_cohort.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_report(overall, by_seed, seed_aggregate, timing_rows, selected,
                 contact_verification=None) -> str:
    lines = [
        "# ALOHA epoch-250 full-cohort accounting", "",
        "## Scope and verification", "",
        "This analysis accounts for the complete 600-start matched held-out cohort: 200 reset starts for each training seed (3, 4, 5), evaluated by both frozen epoch-250 policies. It uses saved final-test JSONs, saved action trajectories, and the previously replay-verified event table. It runs no model inference, new rollout, training, or GPU work.",
        "",
        "All 1,200 path records and replay validations were checked. The final-test reset IDs, environment seeds, policy-sampling seeds, initial-state hashes, and initial-image hashes match within each seed/start pair. Each result JSON's `is_success` flag and aggregate rate match the event-table `R4` flag; R4 step/reward parity and saved-state/reward/contact checks are inherited from and revalidated by `read_replay_tables()`. The six epoch-250 checkpoint files and traces are hashed in the manifest.",
        "",
        "R4 is the official environment success: reward 4, when the receiver/left finger contacts the cube while it is off the table. S10 is the event audit's 10 consecutive right/donor-finger contacts without cube/table contact. It is a post-policy stage classification, not an assigned experimental condition.",
        "",
        "## Full-cohort result", "",
        "| Seed | Starts | GR00T R4 | Qwen R4 | Gap (count) | Gap (pp) | GR00T S10 | Qwen S10 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seed_aggregate:
        lines.append(f"| {row['training_seed']} | 200 | {row['GR00T_R4_n']} | {row['Qwen_R4_n']} | "
                     f"{int(row['R4_gap_count_GR00T_minus_Qwen']):+d} | "
                     f"{float(row['R4_gap_pp_within_seed']):+.1f} | {row['GR00T_S10_n']} | {row['Qwen_S10_n']} |")
    lines.extend([
        "| **All** | **600** | **313** | **172** | **+141** | **+23.5** | **407** | **281** |",
        "",
        "The seed-level official rates are GR00T/Qwen 49.5%/34.5%, 42.5%/18.0%, and 64.5%/33.5%. The observed GR00T-minus-Qwen difference is positive for each independently trained seed; the 600 reset starts remain paired outcomes within only three trained-head pairs.",
        "",
        "## Where the R4 gap sits across S10 stages", "",
        "| Pair stratum from S10 status | Starts | Both R4 | GR00T-only R4 | Qwen-only R4 | Neither R4 | GR00T R4 | Qwen R4 | ΔR4 count | Gap within stratum (pp) | Contribution to full +23.5 pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in overall:
        lines.append(
            f"| {row['s10_pair_stratum'].replace('_', ' ')} | {row['matched_starts_n']} | "
            f"{row['both_R4_pairs']} | {row['GR00T_only_R4_pairs']} | {row['Qwen_only_R4_pairs']} | "
            f"{row['neither_R4_pairs']} | {row['GR00T_official_R4_n']} | {row['Qwen_official_R4_n']} | "
            f"{int(row['R4_gap_count_GR00T_minus_Qwen']):+d} | {float(row['within_stratum_R4_gap_pp']):+.1f} | "
            f"{float(row['contribution_to_full_cohort_gap_pp']):+.1f} pp |"
        )
    lines.extend([
        "",
        "The signed stratum contributions sum to the full-cohort +141 official-R4 difference. The two asymmetric S10 strata contribute a net +103 R4 outcomes (GR00T-only S10: +133; Qwen-only S10: −30). The both-S10 stratum contributes +38; the neither-S10 stratum contributes zero. Thus most of this fixed-horizon difference appears in matched starts where only one policy reached the sustained-pickup stage. Because the strata are defined by each policy's observed outcome, this is descriptive accounting, not a causal effect of pickup.",
        "",
        "![Paired R4 outcomes and signed differences by S10 stratum](strata_r4_decomposition.png)",
        "",
        "## Event timing, non-pickups, and early R4", "",
        "| Seed | Head | N | S10 | No S10 | R4 | R4 without S10 | R4 before S10 confirmation | R4 on confirmation | R4 after confirmation | No R4 by 400 | No S10 and no R4 | S10 but no R4 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in timing_rows:
        lines.append(
            f"| {row['training_seed']} | {row['backbone']} | {row['episode_denominator']} | {row['S10_n']} | "
            f"{row['no_S10_n']} | {row['R4_n']} | {row['R4_without_S10_n']} | "
            f"{row['R4_before_S10_confirmation_n']} | {row['R4_on_S10_confirmation_n']} | "
            f"{row['R4_after_S10_confirmation_n']} | {row['no_R4_through_400_n']} | "
            f"{row['no_S10_and_no_R4_n']} | {row['S10_but_no_R4_n']} |"
        )
    lines.extend([
        "",
        "There are no official R4 events without an S10 confirmation, before it, or on the same step in these saved paths; all 485 official R4 events follow S10. The cumulative timing plot divides R4 events by all 200 held-out starts per seed/head. A path without R4—including a path that never reached S10—remains a non-event in that denominator through step 400. This avoids dropping non-pickups from the timing curve. The timing classes are still listed explicitly so an early event would be visible rather than silently folded into post-S10 timing.",
        "",
        "![Cumulative official R4 timing for all starts](r4_cumulative_timing_full_cohort.png)",
        "",
        "The earlier 220-start equal-budget result is a separate conditional comparison: it includes only starts where both policies reached S10 and allows the same 160 post-S10 actions. It is not an estimate of this full 600-start cohort; see the [equal-window report](../aloha_equal_pickup_time/report.md).",
        "",
        "## Deterministic next pre-pickup probe", "",
        "The full-cohort decomposition puts the largest signed contribution in starts where only one head reaches S10. The next prediction query should inspect the native decision before first donor/cube contact. In Gym-Aloha, R1 marks right/donor-finger cube contact (including table-supported contact), and R2 marks donor contact while the cube is off the table. The selector uses the first saved R1/R2 reward as a candidate timing bound, not as definitive contact evidence: receiver rewards R3/R4 can take precedence. Replay contact flags must verify that the chosen query state and its preceding path are actually pre-contact before any feature inference.",
        "",
        "The frozen candidate selector chooses the lowest initial-state ID for each seed × winner direction among pairs where the same policy is both S10-only and R4-only, both source replays pass, and the winner has a saved R1/R2 event. For each chosen reset, use both archived source-path states at the native query before the earlier of the two first saved R1/R2 events. The query index is `1 + 8 floor((min(first_reward_1_or_2_steps) − 1)/8)` in 1-based action numbering. This schedules the action query at a native 8-action replan boundary; exact replay contact flags are a required pre-inference gate. Cross-evaluate both native epoch-250 backbone+head stacks on each exact image/state input with identical instruction, normalization, and paired diffusion noise. The two source paths are separate states; do not claim a shared physical state across heads.",
        "",
        "Primary action metric: for the first 8 commands of each predicted 16-step chunk, map the absolute right-arm joint targets (action dimensions 7–12) to the ALOHA MuJoCo kinematic model and measure the change in minimum surface clearance between the right donor fingers and the cube. Positive clearance reduction means the commanded target posture is geometrically closer; it is a kinematic target-only proxy, not executed motion, contact, or grasp. Report the raw right-gripper command (dimension 13) separately, without thresholding it as proof of closure. Preserve paired starts, summarize by seed/direction, and show both source-path queries. Do not infer causality from native-head output differences or run an action intervention unless a repeatable candidate emerges.",
        "",
        "Selected candidates: `next_probe_selection.csv`. The outcome-based start selector is frozen before feature inference; no model output was used to choose starts. It uses the saved per-step R1/R2 reward timing as a candidate timing bound; replay contact flags verify the actual finger-contact state because reward precedence can hide simultaneous contacts. No inference has been run for this follow-up.",
        "",
        "| Seed | R4-only winner | Reset ID | First R1/R2 action (GR00T/Qwen) | Query action | Donor or receiver contact through query state |",
        "|---:|---|---:|---:|---:|---|",
    ])
    verification_by_key = {}
    for row in contact_verification or []:
        verification_by_key.setdefault((int(row["training_seed"]),
                                        int(row["initial_state_id"])), []).append(row)
    for candidate in selected:
        seed, start = int(candidate["training_seed"]), int(candidate["initial_state_id"])
        pair_rows = verification_by_key.get((seed, start), [])
        strict = len(pair_rows) == 2 and all(
            str(row["strict_precontact_query"]).lower() == "true" for row in pair_rows)
        contact_status = "verified absent in both paths" if strict else "pending / did not pass"
        lines.append(
            f"| {seed} | {candidate['winner_direction']} | {start} | "
            f"{candidate['groot_first_reward_1_or_2_step'] or '—'}/"
            f"{candidate['qwen_first_reward_1_or_2_step'] or '—'} | "
            f"{candidate['query_action_step_before_first_paired_reward_1_or_2']} | {contact_status} |"
        )
    strict_by_key = {}
    for row in (contact_verification or []):
        key = (int(row["training_seed"]), int(row["initial_state_id"]))
        strict_by_key.setdefault(key, []).append(
            str(row["strict_precontact_query"]).lower() == "true")
    strict_candidates = sum(
        len(strict_by_key.get((int(candidate["training_seed"]), int(candidate["initial_state_id"])), [])) == 2
        and all(strict_by_key[(int(candidate["training_seed"]), int(candidate["initial_state_id"]))])
        for candidate in selected
    )
    contact_gate_text = (
        f"The saved-action contact gate passes {strict_candidates}/{len(selected)} selected starts. "
        "It checks exact finger-contact flags along both path prefixes and at each query observation; "
        "the query input is reconstructed from the replayed simulator state and does not execute the query action. "
        "The exact query inputs are saved in `probe_query_observations.npz`; per-path flags and image hashes are in "
        "`probe_contact_verification.csv`, with provenance in `probe_contact_verification_manifest.json`."
        if contact_verification else
        "The contact gate has not yet run. Do not treat this reward-based candidate timing as verified pre-contact; "
        "replay the selected saved-action prefixes and check actual donor/receiver contact before feature inference."
    )
    lines.extend([
        "",
        contact_gate_text,
        "",
        "## Reproduction and provenance", "",
        "Run from the repository root in the existing `vla` environment. This CPU-only script reads the saved JSONs, traces, and replay audit tables; it rechecks the full cohort and checkpoint/trajectory hashes but performs no simulator stepping or model inference.",
        "",
        "```powershell",
        "conda run -n vla python scripts/analysis/analyze_aloha_full_cohort.py",
        "conda run -n vla python scripts/analysis/verify_aloha_probe_contact_gate.py",
        "```",
        "",
        "Outputs include `episode_stage_classification.csv`, `paired_stage_outcomes.csv`, per-seed and overall stratum/timing tables, `next_probe_selection.csv`, the two plots, and the contact-gate CSV/NPZ. `manifest.json` records checkpoint, result, trace, replay-audit, and source-code hashes plus runtime and output hashes; the contact-gate manifest separately records its replay inputs and saved observation hashes. The large source trajectories/checkpoints remain local durable study data and are not copied into this output directory.",
        "",
        "## Limits", "",
        "The cohort is fixed to these six epoch-250 heads and their matched 200-start seed cohorts. S10 strata are post-policy outcomes and the reset-start contributions are not independent trained-policy replicates. The paired decomposition shows where the observed R4 difference accumulates, but does not establish that S10 causes R4 or explain why one backbone reaches S10 more often. The next probe is also native-head descriptive evidence; predicted targets are not executed.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pair_rows, episode_rows, records, checkpoints, traces, results, inputs, handover_dir = load_verified_cohort()
    # Attach the pair-level S10 stratum to each path row for direct audit.
    pair_strata = {(int(r["training_seed"]), int(r["initial_state_id"])): r["s10_stratum"]
                   for r in pair_rows}
    for row in episode_rows:
        row["pair_s10_stratum"] = pair_strata[(int(row["training_seed"]),
                                              int(row["initial_state_id"]))]

    by_seed = [row for seed in SEEDS for row in summarize_strata(pair_rows, seed)]
    overall = summarize_strata(pair_rows, None)
    if {r["s10_pair_stratum"]: int(r["R4_gap_count_GR00T_minus_Qwen"]) for r in overall} != EXPECTED_OVERALL_STRATUM_DELTA:
        raise ValueError("Unexpected full-cohort R4 decomposition")
    timing_rows = summarize_timing(episode_rows)
    seed_aggregate = []
    for seed in SEEDS:
        g = [r for r in episode_rows if int(r["training_seed"]) == seed and r["backbone"] == "GR00T"]
        q = [r for r in episode_rows if int(r["training_seed"]) == seed and r["backbone"] == "Qwen"]
        gr4 = sum(bool(r["official_r4"]) for r in g)
        qr4 = sum(bool(r["official_r4"]) for r in q)
        gs10 = sum(bool(r["s10_reached"]) for r in g)
        qs10 = sum(bool(r["s10_reached"]) for r in q)
        seed_aggregate.append({
            "training_seed": seed, "matched_starts_n": 200,
            "GR00T_R4_n": gr4, "Qwen_R4_n": qr4,
            "GR00T_R4_rate": gr4 / 200, "Qwen_R4_rate": qr4 / 200,
            "R4_gap_count_GR00T_minus_Qwen": gr4 - qr4,
            "R4_gap_pp_within_seed": 100 * (gr4 - qr4) / 200,
            "GR00T_S10_n": gs10, "Qwen_S10_n": qs10,
            "GR00T_S10_rate": gs10 / 200, "Qwen_S10_rate": qs10 / 200,
        })
    selected = select_precontact_probe_cases(pair_rows, episode_rows)

    write_csv(OUT / "episode_stage_classification.csv", episode_rows)
    write_csv(OUT / "paired_stage_outcomes.csv", pair_rows)
    write_csv(OUT / "strata_r4_by_seed.csv", by_seed)
    write_csv(OUT / "strata_r4_overall.csv", overall)
    write_csv(OUT / "r4_timing_by_seed.csv", timing_rows)
    write_csv(OUT / "per_seed_official_outcomes.csv", seed_aggregate)
    if selected:
        write_csv(OUT / "next_probe_selection.csv", selected)
    write_decomposition_plot(overall, by_seed)
    write_timing_plot(episode_rows, timing_rows)
    contact_path = OUT / "probe_contact_verification.csv"
    contact_verification = []
    if contact_path.is_file():
        with contact_path.open(newline="", encoding="utf-8") as stream:
            contact_verification = list(csv.DictReader(stream))
    report = build_report(overall, by_seed, seed_aggregate, timing_rows, selected,
                          contact_verification)
    (OUT / "report.md").write_text(report, encoding="utf-8")

    for path in (Path(__file__).resolve(), Path(__file__).resolve().with_name("analyze_aloha_handover.py"),
                 Path(__file__).resolve().with_name("run_aloha_equal_pickup_time.py"),
                 Path(__file__).resolve().with_name("verify_aloha_probe_contact_gate.py"),
                 ROOT / "envs" / "aloha_env.py", ROOT / "experiment_protocol.py",
                 handover_dir / "episode_handover_events.csv", handover_dir / "replay_validation.csv",
                 handover_dir / "manifest.json"):
        inputs[path.relative_to(ROOT).as_posix()] = {
            "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    outputs = {path.relative_to(ROOT).as_posix(): sha256(path)
               for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    manifest = {
        "scope": "Full matched epoch-250 ALOHA held-out cohort; saved result/trajectory accounting only; no training, inference, simulator replay, or GPU.",
        "study_id": STUDY, "plan_id_prefix": PLAN, "training_seeds": list(SEEDS),
        "matched_starts_per_seed": 200, "matched_starts": len(pair_rows),
        "episode_paths": len(episode_rows), "replay_validations_passed": 1200,
        "official_json_r4_mismatches": 0,
        "official_r4_by_seed": EXPECTED_R4_BY_SEED,
        "s10_strata_by_seed": EXPECTED_S10_STRATA,
        "overall_r4_stratum_delta": EXPECTED_OVERALL_STRATUM_DELTA,
        "pre_s10_or_without_s10_r4_n": sum(
            int(r["R4_without_S10_n"]) + int(r["R4_before_S10_confirmation_n"])
            + int(r["R4_on_S10_confirmation_n"]) for r in timing_rows),
        "checkpoint_hashes": {
            f"{model}_seed_{seed}": {"path": checkpoints[(seed, model)].relative_to(ROOT).as_posix(),
                                      "sha256": sha256(checkpoints[(seed, model)]), "epoch": 250}
            for seed in SEEDS for model, _ in MODELS},
        "next_probe_selection": selected,
        "next_probe_outcome_selected": True,
        "next_probe_model_inference_run": False,
        "timing_denominator": "all 200 matched starts per head and seed; no-R4 episodes remain non-events through action step 400",
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                    "gpu_used": False, "matplotlib": __import__("matplotlib").__version__},
        "inputs_sha256": inputs, "outputs_sha256": outputs,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(pair_rows)} matched starts / {len(episode_rows)} paths; "
          f"R4 totals GR00T=313 Qwen=172; next-probe candidates={len(selected)}")


if __name__ == "__main__":
    main()
