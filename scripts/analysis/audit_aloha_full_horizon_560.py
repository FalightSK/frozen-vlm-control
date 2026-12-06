"""Audit which saved ALOHA paths account for the remaining R4 gap at action 560."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/analysis/aloha_full_horizon_560/remaining_gap_audit_v1"
PAIRED = ROOT / "docs/analysis/aloha_full_horizon_560/paired_paths.csv"
EVENT_DIR = ROOT / "asset/tmp_analysis/five_question_followup_v1/aloha"
EVENT_CSV = EVENT_DIR / "aloha_event_metrics.csv"
EVENT_MANIFEST = EVENT_DIR / "manifest.json"
STAGE_SOURCE = ROOT / "docs/analysis/aloha_full_cohort/episode_stage_classification.csv"
RUN_DIR = ROOT / "asset/durable/aloha/full_horizon_560/aloha_progression_250_v1"
RECORD_DIR = RUN_DIR / "records"
ARCHIVE_LIMIT = 400
DEADLINE = 560
SEEDS = (3, 4, 5)
MODELS = ("GR00T", "Qwen")
CONTACT_CATEGORIES = (
    "No donor contact by 560",
    "Donor contact by 400; no S10 by 560",
    "First donor contact after 400; no S10 by 560",
)
OUTCOMES = ("both R4", "GR00T-only R4", "Qwen-only R4", "neither R4")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_receipt(path: Path) -> dict:
    try:
        label = path.relative_to(ROOT).as_posix()
    except ValueError:
        label = str(path)
    return {"path": label, "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def optional_int(value) -> int | None:
    return None if value in (None, "") else int(value)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify_loser_contact(contact_step: int | None, s10_step: int | None) -> str:
    """Classify a non-S10 path by its exact first donor-finger/cube contact."""
    if s10_step is not None:
        raise ValueError("This category is only defined for the policy without S10")
    if contact_step is None:
        return CONTACT_CATEGORIES[0]
    if not 1 <= contact_step <= DEADLINE:
        raise ValueError(f"Donor contact is outside the 1..{DEADLINE} action window: {contact_step}")
    return CONTACT_CATEGORIES[1] if contact_step <= ARCHIVE_LIMIT else CONTACT_CATEGORIES[2]


def r4_outcome(groot_r4: int | None, qwen_r4: int | None) -> str:
    g, q = groot_r4 is not None, qwen_r4 is not None
    return {
        (True, True): OUTCOMES[0],
        (True, False): OUTCOMES[1],
        (False, True): OUTCOMES[2],
        (False, False): OUTCOMES[3],
    }[(g, q)]


def contact_to_s10_actions(contact_step: int, s10_step: int) -> int:
    if not (1 <= contact_step <= s10_step <= DEADLINE):
        raise ValueError(f"Expected 1 <= donor contact <= S10 <= {DEADLINE}")
    return s10_step - contact_step + 1


def actions_after_s10(s10_step: int) -> int:
    if not 1 <= s10_step <= DEADLINE:
        raise ValueError(f"S10 outside 1..{DEADLINE}: {s10_step}")
    return DEADLINE - s10_step


def validate_archived_s10_onset(onset_step: int | None, confirmation_step: int | None) -> None:
    if (onset_step is None) != (confirmation_step is None):
        raise ValueError("Archived S10 onset and confirmation presence differ")
    if onset_step is not None and confirmation_step != onset_step + 9:
        raise ValueError("A ten-action run confirms nine actions after its onset")


def exactly_one_s10(groot_s10: int | None, qwen_s10: int | None) -> bool:
    return (groot_s10 is None) != (qwen_s10 is None)


def validate_r4_follows_s10(s10_step: int | None, r4_step: int | None) -> None:
    if r4_step is not None and (s10_step is None or r4_step <= s10_step):
        raise ValueError("Every observed R4 must follow an S10 confirmation")


def verify_event_manifest() -> dict:
    manifest = json.loads(EVENT_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("replayed_episode_count") != 1200 or len(manifest.get("replay_validation", [])) != 1200:
        raise ValueError("Archived contact replay manifest does not cover 1,200 paths")
    if any(
        row.get("replay_status") != "passed"
        or not row.get("reset_and_initial_image_hashes_match")
        or not row.get("all_pre_next_states_and_rewards_match")
        or not row.get("every_step_contact_matches_reward")
        for row in manifest["replay_validation"]
    ):
        raise ValueError("Archived contact replay has an unverified path")
    expected = {entry["path"]: entry for entry in manifest["outputs"]}
    for rel, entry in expected.items():
        path = EVENT_DIR / rel
        if not path.is_file() or path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Archived event-replay output failed its manifest: {rel}")
    for entry in manifest["inputs"]:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Archived event-replay input failed its manifest: {entry['path']}")
    return manifest


def verify_locked_matched_starts(lock: dict, paired_rows: dict, stage_rows: dict) -> None:
    for seed in SEEDS:
        heads = {}
        for model in MODELS:
            group = lock["groups"].get(f"{seed}/{model}")
            if not group or group.get("seed") != seed or group.get("model") != model:
                raise ValueError(f"Continuation lock is missing head {seed}/{model}")
            episodes = {}
            for episode in group["episodes"]:
                start = int(episode["initial_state_id"])
                if start in episodes:
                    raise ValueError(f"Duplicate locked episode {seed}/{model}/{start}")
                episodes[start] = episode
            if set(episodes) != set(range(10000, 10200)):
                raise ValueError(f"Unexpected locked reset IDs in {seed}/{model}")
            heads[model] = episodes

        for start in range(10000, 10200):
            g, q = heads["GR00T"][start], heads["Qwen"][start]
            for field in ("initial_state_sha256", "initial_observation_sha256", "environment_seed", "policy_sampling_seed"):
                if g[field] != q[field]:
                    raise ValueError(f"The two heads do not share locked reset/noise inputs at {seed}/{start}/{field}")
            for model, episode in (("GR00T", g), ("Qwen", q)):
                key = seed, start, model
                paired, stage = paired_rows[key], stage_rows[key]
                if (optional_int(paired["s10_by_400"]) != optional_int(episode["s10"])
                        or optional_int(paired["r4_by_400"]) != optional_int(episode["r4"])):
                    raise ValueError(f"Paired-path events differ from continuation lock at {key}")
                if (episode["initial_state_sha256"] != stage["reset_state_sha256"]
                        or episode["initial_observation_sha256"] != stage["reset_image_sha256"]):
                    raise ValueError(f"Locked reset hashes differ from replayed stage source at {key}")


def load_verified_paths() -> tuple[dict, dict, list[dict]]:
    event_manifest = verify_event_manifest()
    lock_path = RUN_DIR / "cohort_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_hash = sha256(lock_path)
    if lock.get("caps") != [400, 450, 500, 560]:
        raise ValueError("Unexpected continuation deadline lock")
    pinned_sources = {
        "script_sha256": ROOT / "scripts/analysis/run_aloha_full_horizon.py",
        "replay_loader_sha256": ROOT / "scripts/analysis/run_aloha_equal_pickup_time.py",
        "stage_source_sha256": STAGE_SOURCE,
    }
    for field, path in pinned_sources.items():
        if sha256(path) != lock.get(field):
            raise ValueError(f"Continuation lock source no longer matches: {field}")

    event_rows = {}
    for row in read_csv(EVENT_CSV):
        key = int(row["training_seed"]), int(row["initial_state_id"]), row["backbone"]
        if key in event_rows or row.get("replay_status", "passed") != "passed":
            raise ValueError(f"Duplicate or failed archived event row: {key}")
        event_rows[key] = row
    if len(event_rows) != 1200:
        raise ValueError(f"Expected 1,200 archived event rows, got {len(event_rows)}")

    stage_rows = {}
    for row in read_csv(STAGE_SOURCE):
        key = int(row["training_seed"]), int(row["initial_state_id"]), row["backbone"]
        if key in stage_rows or row.get("replay_status") != "passed":
            raise ValueError(f"Duplicate or failed paired-path stage-source row: {key}")
        stage_rows[key] = row
    if len(stage_rows) != 1200:
        raise ValueError(f"Expected 1,200 S10/R4 stage-source rows, got {len(stage_rows)}")

    paired_rows = {}
    for row in read_csv(PAIRED):
        seed, start, model = int(row["seed"]), int(row["start"]), row["model"]
        key = seed, start, model
        if key in paired_rows or model not in MODELS or row["observed_extended"] != "True":
            raise ValueError(f"Duplicate, unknown, or unverified paired path: {key}")
        paired_rows[key] = row
    expected_keys = {(seed, start, model) for seed in SEEDS for start in range(10000, 10200) for model in MODELS}
    if paired_rows.keys() != expected_keys:
        raise ValueError("Paired-path table is not the complete frozen 1,200-path cohort")
    verify_locked_matched_starts(lock, paired_rows, stage_rows)

    records = {}
    for path in sorted(RECORD_DIR.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") != "complete" or row.get("lock_sha256") != lock_hash:
            raise ValueError(f"Continuation receipt is incomplete or has a stale lock: {path.name}")
        if row.get("verified_prefix_actions") != ARCHIVE_LIMIT or row.get("max_abs_prefix_difference", float("inf")) > 1e-6:
            raise ValueError(f"Continuation receipt lacks exact-prefix verification: {path.name}")
        key = int(row["seed"]), int(row["start"]), row["model"]
        if key in records or path.stem != f"s{key[0]}_{key[2]}_{key[1]}":
            raise ValueError(f"Duplicate or misnamed continuation receipt: {path.name}")
        records[key] = row

    joined = {}
    for key, path_row in paired_rows.items():
        seed, start, model = key
        event = event_rows[key]
        original_contact = optional_int(event["first_source_contact_step"])
        original_s10_onset = optional_int(event["sustained_pickup_step_10"])
        # The archived event metric stores onset; paired_paths stores the
        # tenth/confirmation action. Keep these two meanings separate.
        original_s10 = optional_int(path_row["s10_by_400"])
        original_r4 = optional_int(event["first_r4_step"])
        stage_source = stage_rows[key]
        if (original_s10 != optional_int(stage_source["s10_confirmation_step"])
                or original_r4 != optional_int(stage_source["first_r4_step"])):
            raise ValueError(f"Paired-path events differ from their locked stage source for {key}")
        try:
            validate_archived_s10_onset(original_s10_onset, original_s10)
        except ValueError as exc:
            raise ValueError(f"Archived S10 onset/confirmation mismatch for {key}: {exc}") from exc
        if original_r4 != optional_int(path_row["r4_by_400"]):
            raise ValueError(f"Archived R4 mismatch for {key}")

        record = records.get(key)
        full_s10 = optional_int(path_row["s10_extended"])
        full_r4 = optional_int(path_row["r4_extended"])
        if original_s10 is not None and full_s10 != original_s10:
            raise ValueError(f"Original S10 changed in extended path for {key}")
        if original_r4 is not None and full_r4 != original_r4:
            raise ValueError(f"Original R4 changed in extended path for {key}")
        if (full_s10 is not None and not 1 <= full_s10 <= DEADLINE) or (full_r4 is not None and not 1 <= full_r4 <= DEADLINE):
            raise ValueError(f"Event outside 1..{DEADLINE} for {key}")
        try:
            validate_r4_follows_s10(full_s10, full_r4)
        except ValueError as exc:
            raise ValueError(f"R4/S10 event order invalid for {key}: {exc}") from exc

        if original_r4 is None:
            if record is None:
                raise ValueError(f"Missing continuation receipt for original timeout {key}")
            if record.get("r4") != full_r4 or record.get("s10") != full_s10:
                raise ValueError(f"Continuation event does not match paired-path table for {key}")
            if full_r4 is not None:
                if full_r4 <= ARCHIVE_LIMIT or record.get("steps") != full_r4:
                    raise ValueError(f"Invalid continuation R4 endpoint for {key}")
            elif record.get("steps") != DEADLINE:
                raise ValueError(f"Non-R4 continuation did not reach action {DEADLINE}: {key}")
            continuation_contact = optional_int(record.get("contact"))
            if original_contact is not None and continuation_contact != original_contact:
                raise ValueError(f"Replay contact differs from saved archive contact for {key}")
            if original_contact is None and continuation_contact is not None and continuation_contact <= ARCHIVE_LIMIT:
                raise ValueError(f"Continuation reports unrecorded pre-400 donor contact for {key}")
            contact_step = original_contact if original_contact is not None else continuation_contact
        else:
            if record is not None:
                raise ValueError(f"Unexpected continuation for a path with archived R4: {key}")
            contact_step = original_contact

        if contact_step is not None and not 1 <= contact_step <= DEADLINE:
            raise ValueError(f"First donor contact outside action window for {key}")
        if full_s10 is not None and (contact_step is None or contact_step > full_s10):
            raise ValueError(f"S10 precedes exact first donor contact for {key}")
        joined[key] = {
            "seed": seed, "start": start, "model": model,
            "s10_step": full_s10, "r4_step": full_r4,
            "first_donor_contact_step": contact_step,
            "archived_first_donor_contact_step": original_contact,
            "archived_s10_onset_step": original_s10_onset,
            "contact_source": "archived_contact_replay" if original_contact is not None else ("continuation_contact_replay" if contact_step is not None else "no_contact_observed"),
            "s10_by_400": original_s10, "r4_by_400": original_r4,
            "record_path": (RECORD_DIR / f"s{seed}_{model}_{start}.json").relative_to(ROOT).as_posix() if record else "",
            "continuation_steps": record["steps"] if record else "",
        }

    if len(records) != sum(row["r4_by_400"] is None for row in joined.values()):
        raise ValueError("Continuation record count does not equal the original-timeout count")
    if len(records) != 715:
        raise ValueError(f"Expected 715 continuation records, got {len(records)}")

    input_paths = [PAIRED, EVENT_CSV, EVENT_MANIFEST, lock_path, RUN_DIR / "runtime.json",
                   ROOT / "scripts/analysis/analyze_aloha_full_horizon_560.py",
                   ROOT / "scripts/analysis/run_aloha_full_horizon.py",
                   ROOT / "scripts/analysis/run_aloha_equal_pickup_time.py",
                   STAGE_SOURCE,
                   ROOT / "asset/tmp_analysis/five_question_followup_v1/aloha/analyze_aloha_stages.py"]
    input_paths.extend(RECORD_DIR / f"s{seed}_{model}_{start}.json" for seed, start, model in records)
    receipts = [file_receipt(path) for path in input_paths]
    receipts.extend(file_receipt(ROOT / entry["path"]) for entry in event_manifest["inputs"])
    return joined, {"event_manifest": event_manifest, "lock_sha256": lock_hash, "input_receipts": receipts}, list(records.values())


def paired_analysis(paths: dict) -> tuple[list[dict], list[dict], list[dict]]:
    pairs = []
    for seed in SEEDS:
        for start in range(10000, 10200):
            g, q = paths[seed, start, "GR00T"], paths[seed, start, "Qwen"]
            gs, qs = g["s10_step"], q["s10_step"]
            if not exactly_one_s10(gs, qs):
                continue
            winner, loser = (g, q) if gs is not None else (q, g)
            category = classify_loser_contact(loser["first_donor_contact_step"], loser["s10_step"])
            outcome = r4_outcome(g["r4_step"], q["r4_step"])
            pairs.append({
                "seed": seed, "start": start, "s10_winner": winner["model"],
                "loser_first_donor_contact_step": loser["first_donor_contact_step"],
                "loser_contact_category": category,
                "groot_s10_step": gs or "", "qwen_s10_step": qs or "",
                "groot_r4_step": g["r4_step"] or "", "qwen_r4_step": q["r4_step"] or "",
                "r4_outcome": outcome,
                "groot_r4": int(g["r4_step"] is not None), "qwen_r4": int(q["r4_step"] is not None),
                "pair_r4_difference_groot_minus_qwen": int(g["r4_step"] is not None) - int(q["r4_step"] is not None),
            })

    category_rows = []
    totals = []
    for seed_label in ("all", *SEEDS):
        for winner in MODELS:
            eligible = [row for row in pairs if row["s10_winner"] == winner and (seed_label == "all" or row["seed"] == seed_label)]
            outcomes = Counter(row["r4_outcome"] for row in eligible)
            totals.append({
                "seed": seed_label, "s10_winner": winner, "exactly_one_s10_pairs": len(eligible),
                **{outcome.replace(" ", "_"): outcomes[outcome] for outcome in OUTCOMES},
                "groot_r4": sum(row["groot_r4"] for row in eligible),
                "qwen_r4": sum(row["qwen_r4"] for row in eligible),
                "groot_minus_qwen_r4": sum(row["pair_r4_difference_groot_minus_qwen"] for row in eligible),
            })
            for category in CONTACT_CATEGORIES:
                rows = [row for row in eligible if row["loser_contact_category"] == category]
                counts = Counter(row["r4_outcome"] for row in rows)
                category_rows.append({
                    "seed": seed_label, "s10_winner": winner, "loser_contact_category": category,
                    "pairs": len(rows), **{outcome.replace(" ", "_"): counts[outcome] for outcome in OUTCOMES},
                    "groot_r4": sum(row["groot_r4"] for row in rows),
                    "qwen_r4": sum(row["qwen_r4"] for row in rows),
                    "groot_minus_qwen_r4": sum(row["pair_r4_difference_groot_minus_qwen"] for row in rows),
                })
    return pairs, category_rows, totals


def pooled_contact_contributions(category_rows: list[dict]) -> list[dict]:
    pooled = []
    for category in CONTACT_CATEGORIES:
        rows = [row for row in category_rows if row["seed"] == "all" and row["loser_contact_category"] == category]
        pooled.append({
            "loser_contact_category": category,
            "pairs": sum(row["pairs"] for row in rows),
            **{outcome.replace(" ", "_"): sum(row[outcome.replace(" ", "_")] for row in rows) for outcome in OUTCOMES},
            "groot_r4": sum(row["groot_r4"] for row in rows),
            "qwen_r4": sum(row["qwen_r4"] for row in rows),
            "groot_minus_qwen_r4": sum(row["groot_minus_qwen_r4"] for row in rows),
        })
    if (sum(row["pairs"] for row in pooled), sum(row["groot_minus_qwen_r4"] for row in pooled)) != (233, 82):
        raise ValueError("Pooled contact-category totals do not reconcile with the exactly-one-S10 subset")
    return pooled


def full_cohort_r4_gap(paths: dict) -> dict:
    categories = Counter()
    overall = Counter()
    for seed in SEEDS:
        for start in range(10000, 10200):
            g, q = paths[seed, start, "GR00T"], paths[seed, start, "Qwen"]
            overall["groot_r4"] += g["r4_step"] is not None
            overall["qwen_r4"] += q["r4_step"] is not None
            g_s10, q_s10 = g["s10_step"] is not None, q["s10_step"] is not None
            group = "both_S10" if g_s10 and q_s10 else "GR00T_only_S10" if g_s10 else "Qwen_only_S10" if q_s10 else "neither_S10"
            categories[group] += int(g["r4_step"] is not None) - int(q["r4_step"] is not None)
    result = {"groot_r4": overall["groot_r4"], "qwen_r4": overall["qwen_r4"],
              "groot_minus_qwen_r4": overall["groot_r4"] - overall["qwen_r4"],
              "s10_group_gap_contributions": dict(categories)}
    if result["groot_r4"] != 376 or result["qwen_r4"] != 277 or result["groot_minus_qwen_r4"] != 99:
        raise ValueError(f"Extended full-cohort R4 totals do not match locked result: {result}")
    if categories != Counter({"both_S10": 17, "GR00T_only_S10": 135, "Qwen_only_S10": -53, "neither_S10": 0}):
        raise ValueError(f"Extended R4 gap does not decompose by S10 group as expected: {categories}")
    return result


def summarize_late_s10(paths: dict) -> tuple[list[dict], list[dict]]:
    late = []
    for row in paths.values():
        s10 = row["s10_step"]
        if s10 is None or s10 <= ARCHIVE_LIMIT:
            continue
        contact = row["first_donor_contact_step"]
        if contact is None:
            raise ValueError(f"Late S10 path has no observed first donor contact: {row}")
        late.append({
            **row,
            "contact_timing": "by_action_400" if contact <= ARCHIVE_LIMIT else "after_action_400",
            "actions_from_first_contact_to_s10_inclusive": contact_to_s10_actions(contact, s10),
            "actions_remaining_after_s10_at_560": actions_after_s10(s10),
            "r4_by_560": int(row["r4_step"] is not None),
            "r4_after_s10_actions": row["r4_step"] - s10 if row["r4_step"] is not None else "",
        })
    summaries = []
    for model in MODELS:
        for seed_label in ("all", *SEEDS):
            rows = [r for r in late if r["model"] == model and (seed_label == "all" or r["seed"] == seed_label)]
            delays = [r["actions_from_first_contact_to_s10_inclusive"] for r in rows]
            remaining = [r["actions_remaining_after_s10_at_560"] for r in rows]
            summaries.append({
                "model": model, "seed": seed_label, "late_s10_paths": len(rows),
                "first_donor_contact_by_400": sum(r["contact_timing"] == "by_action_400" for r in rows),
                "first_donor_contact_after_400": sum(r["contact_timing"] == "after_action_400" for r in rows),
                "no_donor_contact": sum(r["first_donor_contact_step"] is None for r in rows),
                "r4_by_560": sum(r["r4_by_560"] for r in rows),
                "median_contact_to_s10_actions_inclusive": statistics.median(delays) if delays else "",
                "min_contact_to_s10_actions_inclusive": min(delays) if delays else "",
                "max_contact_to_s10_actions_inclusive": max(delays) if delays else "",
                "median_actions_remaining_after_s10": statistics.median(remaining) if remaining else "",
                "min_actions_remaining_after_s10": min(remaining) if remaining else "",
                "max_actions_remaining_after_s10": max(remaining) if remaining else "",
            })
    return late, summaries


def make_figure(category_rows: list[dict], late_rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    overall = [row for row in category_rows if row["seed"] == "all"]
    group_rows = [row for row in overall if row["pairs"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.3, 1]})
    colors = {"both_R4": "#8172b2", "GR00T-only_R4": "#178a70", "Qwen-only_R4": "#d27a2c", "neither_R4": "#a5a9ad"}
    names = ("both_R4", "GR00T-only_R4", "Qwen-only_R4", "neither_R4")
    labels = {"both_R4": "Both R4", "GR00T-only_R4": "GR00T-only R4", "Qwen-only_R4": "Qwen-only R4", "neither_R4": "Neither R4"}
    ypositions = list(range(len(group_rows)))
    for y, row in zip(ypositions, group_rows):
        left = 0
        for outcome in names:
            count = row[outcome]
            if count:
                ax1.barh(y, count, left=left, color=colors[outcome], height=.72)
                if count >= 5:
                    ax1.text(left + count / 2, y, str(count), ha="center", va="center", fontsize=8, color="white" if outcome != "neither_R4" else "#333333")
                left += count
    ax1.set_yticks(ypositions, [f"{r['s10_winner']} S10 wins; {r['loser_contact_category'].replace('No donor contact by 560', 'loser no contact').replace('Donor contact by 400; no S10 by 560', 'loser contact ≤400').replace('First donor contact after 400; no S10 by 560', 'loser contact >400')} (n={r['pairs']})" for r in group_rows])
    ax1.invert_yaxis()
    ax1.set_xlabel("Number of matched starts")
    ax1.set_title("R4 outcomes within exactly-one-S10 pairs")
    ax1.grid(axis="x", alpha=.2)
    ax1.legend(handles=[Patch(facecolor=colors[name], label=labels[name]) for name in names],
               frameon=False, fontsize=8, loc="lower right")

    model_color = {"GR00T": "#187965", "Qwen": "#c56927"}
    seed_marker = {3: "o", 4: "s", 5: "^"}
    for row in late_rows:
        marker = seed_marker[row["seed"]]
        face = model_color[row["model"]] if row["r4_by_560"] else "white"
        ax2.scatter(row["actions_from_first_contact_to_s10_inclusive"], row["actions_remaining_after_s10_at_560"],
                    marker=marker, s=54, facecolors=face, edgecolors=model_color[row["model"]], linewidths=1.2, alpha=.9)
    ax2.set_xlabel("Actions from first donor contact to S10 confirmation\n(inclusive; may include contact interruptions)")
    ax2.set_ylabel("Actions remaining after S10 at deadline 560")
    ax2.set_title("Late S10 paths: timing and R4 by 560")
    ax2.set_xlim(left=0)
    ax2.set_ylim(-5, DEADLINE - ARCHIVE_LIMIT + 5)
    ax2.grid(alpha=.2)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=model_color[m], markeredgecolor=model_color[m], label=m, markersize=7)
        for m in MODELS
    ] + [
        Line2D([0], [0], marker="o", color="#555", markerfacecolor="#555", label="R4 by 560", markersize=7),
        Line2D([0], [0], marker="o", color="#555", markerfacecolor="white", label="No R4 by 560", markersize=7),
    ] + [Line2D([0], [0], marker=seed_marker[s], color="#555", markerfacecolor="white", label=f"Seed {s}", markersize=6) for s in SEEDS]
    fig.suptitle("Extended ALOHA horizon accounting: paired R4 outcomes and late pickup timing", fontsize=13, y=.97)
    fig.subplots_adjust(left=.28, right=.98, top=.88, bottom=.23, wspace=.22)
    fig.legend(handles=legend, ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(.63, .015))
    fig.savefig(OUT / "remaining_gap_and_late_s10.png", dpi=180)
    plt.close(fig)


def build_report(pairs: list[dict], categories: list[dict], totals: list[dict], contributions: list[dict], late: list[dict], late_summary: list[dict], cohort: dict) -> str:
    exact = [row for row in pairs]
    g_total = sum(row["groot_r4"] for row in exact)
    q_total = sum(row["qwen_r4"] for row in exact)
    gap = g_total - q_total
    if (len(exact), gap, len(late)) != (233, 82, 77):
        raise ValueError(f"Locked-result reconciliation changed: exact-one={len(exact)}, gap={gap}, late-S10={len(late)}")
    pooled = {row["s10_winner"]: row for row in totals if row["seed"] == "all"}
    lines = [
        "# What remains of the ALOHA R4 gap by action 560", "",
        "This audit reuses the completed 560-action paired-path table and its 715 saved continuations. It ran no training, model inference, simulator rollout, or new policy action. Each physical start is represented under six independently trained heads (three training seeds per backbone); starts, not trajectories within one head, are the matched conditions.", "",
        "**Finding.** Among the 233 starts where exactly one backbone reached S10 by action 560, GR00T recorded R4 on **%d** starts and Qwen on **%d**, a net **%+d** R4 difference. Only discordant R4 outcomes change this net: see the both/one/neither counts below. The table classifies the S10-losing policy by its first exact donor-finger/cube contact, not by a reward code." % (g_total, q_total, gap), "",
        f"Across all 600 matched starts, the 560-action R4 totals are GR00T {cohort['groot_r4']} and Qwen {cohort['qwen_r4']} (+{cohort['groot_minus_qwen_r4']}). Exactly-one-S10 starts account for +82 of that gap; both-S10 starts account for +17, and neither-S10 starts for 0. The +82 subgroup is therefore most of the total gap, not the whole gap.",
        "Every R4 in the 1,200 joined paths followed an earlier S10 confirmation; none occurred before or on the confirmation action.", "",
        "## The 233 exactly-one-S10 matched starts", "",
        "S10 is the tenth action in a run of ten consecutive right/donor-finger–cube contact steps with no cube/table contact. The paired-path table stores this confirmation action; the archived event metric's `sustained_pickup_step_10` stores the run onset. The join verifies confirmation = onset + 9 for every S10 already present by action 400. The losing policy is classified as no exact donor contact through 560; first contact on actions 1–400 but no S10 by 560; or first contact on actions 401–560 but no S10 by 560. R4 is the task's receiver-side success reward. These are outcome counts, not a claim that every S10-discordant start contributes an R4 difference.", "",
        "| S10 winner | Losing policy's first donor contact | Pairs | Both R4 | GR00T-only R4 | Qwen-only R4 | Neither R4 | Net GR00T−Qwen R4 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in categories:
        if row["seed"] != "all":
            continue
        lines.append(f"| {row['s10_winner']} | {row['loser_contact_category']} | {row['pairs']} | {row['both_R4']} | {row['GR00T-only_R4']} | {row['Qwen-only_R4']} | {row['neither_R4']} | {row['groot_minus_qwen_r4']:+} |")
    lines.extend([
        "",
        "### Net R4 contribution by losing-policy contact category",
        "",
        "Each pair contributes +1 only for GR00T-only R4, −1 only for Qwen-only R4, and 0 for both or neither. Pooling across which backbone reached S10 first gives:",
        "",
        "| Losing policy's first donor contact | Pairs | Both R4 | GR00T-only R4 | Qwen-only R4 | Neither R4 | Net GR00T−Qwen |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in contributions:
        lines.append(f"| {row['loser_contact_category']} | {row['pairs']} | {row['both_R4']} | {row['GR00T-only_R4']} | {row['Qwen-only_R4']} | {row['neither_R4']} | {row['groot_minus_qwen_r4']:+} |")
    lines.extend([
        "",
        "These pooled contributions are +41 (no contact), +33 (contact by 400), and +8 (first contact after 400), summing to +82. Contact before S10 without later S10 does not say whether the loss was a failed grasp, a dropped cube, or a brief table recontact; this accounting does not identify the physical cause.",
        "",
        "### Per training seed and S10-win direction",
        "",
        "| Seed | S10 winner | Pairs | Both R4 | GR00T-only | Qwen-only | Neither | Net GR00T−Qwen |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in totals:
        if row["seed"] == "all":
            continue
        lines.append(f"| {row['seed']} | {row['s10_winner']} | {row['exactly_one_s10_pairs']} | {row['both_R4']} | {row['GR00T-only_R4']} | {row['Qwen-only_R4']} | {row['neither_R4']} | {row['groot_minus_qwen_r4']:+} |")
    lines.extend([
        "",
        "The seed rows are descriptive: three independently trained heads per backbone are the training-seed replicates. The 233 start pairs are not 233 independent training replicates.",
        "",
        "## Paths that first reached S10 after action 400",
        "",
        f"There are **{len(late)}** such paths; all had observed donor contact: {sum(r['contact_timing'] == 'by_action_400' for r in late)} first contacted by action 400, {sum(r['contact_timing'] == 'after_action_400' for r in late)} first contacted after action 400, and 0 with no contact. The following interval counts actions from first exact donor contact through the S10 confirmation action, inclusive; it is not a continuous grip-duration measure and may include interruptions. Available actions means `560 − S10 confirmation action`; it is opportunity remaining under the cutoff, not additional observed execution after the episode ended.",
        "",
        "| Model | Seed | Late S10 paths | First donor contact ≤400 | First donor contact 401–560 | No contact | R4 by 560 | Contact→S10 actions, median [min, max] | Actions left after S10, median [min, max] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in late_summary:
        if row["seed"] == "all":
            continue
        lines.append(f"| {row['model']} | {row['seed']} | {row['late_s10_paths']} | {row['first_donor_contact_by_400']} | {row['first_donor_contact_after_400']} | {row['no_donor_contact']} | {row['r4_by_560']} | {row['median_contact_to_s10_actions_inclusive']} [{row['min_contact_to_s10_actions_inclusive']}, {row['max_contact_to_s10_actions_inclusive']}] | {row['median_actions_remaining_after_s10']} [{row['min_actions_remaining_after_s10']}, {row['max_actions_remaining_after_s10']}] |")
    lines.extend(["", "| Model | Late S10 paths | First donor contact ≤400 | First donor contact 401–560 | No contact | R4 by 560 | Contact→S10 median [min, max] | Actions left after S10 median [min, max] |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in late_summary:
        if row["seed"] != "all":
            continue
        lines.append(f"| {row['model']} | {row['late_s10_paths']} | {row['first_donor_contact_by_400']} | {row['first_donor_contact_after_400']} | {row['no_donor_contact']} | {row['r4_by_560']} | {row['median_contact_to_s10_actions_inclusive']} [{row['min_contact_to_s10_actions_inclusive']}, {row['max_contact_to_s10_actions_inclusive']}] | {row['median_actions_remaining_after_s10']} [{row['min_actions_remaining_after_s10']}, {row['max_actions_remaining_after_s10']}] |")
    lines.extend(["", "![R4 outcomes for exactly-one-S10 starts and late-S10 timing](remaining_gap_and_late_s10.png)", "", "## Contact and censoring definitions", "", "First donor contact is exact geometry contact between `red_box` and `vx300s_right/10_right_gripper_finger` in the saved episode replay. For original 400-action paths the first-contact action comes from `first_source_contact_step` in the 1,200-row saved contact-replay table. For original timeouts, the 715 saved continuations replay the archived prefix and record first contact through action 560; each continuation contact was checked against the archived contact metric, and no continuation-only contact was reported at or before 400. Contact is not inferred from reward. Original paths ended at R4 or their 400-action limit; continuations that did not reach R4 were observed to action 560. In Gymnasium terminology, reaching the configured time limit is truncation, distinct from natural environment termination ([TimeLimit documentation](https://gymnasium.farama.org/main/api/wrappers/misc_wrappers/)).", "", "## Reproduction and provenance", "", "From the repository root in the existing analysis environment:", "", "```powershell", "C:\\Users\\SK\\miniconda3\\envs\\vla\\python.exe scripts/analysis/audit_aloha_full_horizon_560.py", "```", "", "The script verifies the archived 1,200-path event-replay manifest, all its recorded source/output hashes, the cohort lock and matched reset hashes, all 715 continuation receipts and their 400-action prefix-parity flags, and consistency with `paired_paths.csv` before writing results. The complete join is in `joined_path_audit.csv`; pair-level rows and seed summaries are linked below. `provenance_manifest.json` records input/output sizes and SHA-256 digests. The source caches, checkpoints, traces, and raw continuations are ignored durable data; the analysis script and this report/figure/CSV outputs are project files.", "", "[Pair-level exactly-one-S10 rows](exact_one_s10_pairs.csv) · [Contact-category counts by seed/direction](exact_one_s10_by_loser_contact.csv) · [Pooled R4 contribution by contact category](exact_one_s10_contact_contributions.csv) · [Seed/direction totals](exact_one_s10_by_seed_direction.csv) · [Late-S10 paths](late_s10_paths.csv) · [Full joined audit](joined_path_audit.csv)", ""])
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths, source_info, records = load_verified_paths()
    pairs, category_rows, totals = paired_analysis(paths)
    contributions = pooled_contact_contributions(category_rows)
    cohort = full_cohort_r4_gap(paths)
    late_rows, late_summary = summarize_late_s10(paths)
    if len(pairs) != 233 or sum(row["pair_r4_difference_groot_minus_qwen"] for row in pairs) != 82:
        raise ValueError("Exactly-one-S10 matched subset does not reproduce n=233 / net +82 R4")
    if len(late_rows) != 77:
        raise ValueError(f"Expected 77 late-S10 paths, got {len(late_rows)}")

    joined_rows = [paths[key] for key in sorted(paths)]
    write_csv(OUT / "joined_path_audit.csv", joined_rows)
    write_csv(OUT / "exact_one_s10_pairs.csv", pairs)
    write_csv(OUT / "exact_one_s10_by_loser_contact.csv", category_rows)
    write_csv(OUT / "exact_one_s10_contact_contributions.csv", contributions)
    write_csv(OUT / "exact_one_s10_by_seed_direction.csv", totals)
    write_csv(OUT / "late_s10_paths.csv", late_rows)
    write_csv(OUT / "late_s10_by_model_seed.csv", late_summary)
    make_figure(category_rows, late_rows)
    report = build_report(pairs, category_rows, totals, contributions, late_rows, late_summary, cohort)
    (OUT / "report.md").write_text(report, encoding="utf-8")

    outputs = sorted(path for path in OUT.iterdir() if path.is_file() and path.name != "provenance_manifest.json")
    manifest = {
        "analysis": "ALOHA full-horizon-560 remaining pickup-gap audit",
        "deadline_actions": DEADLINE,
        "archived_prefix_actions": ARCHIVE_LIMIT,
        "training_or_inference_or_rollout_performed": False,
        "joined_path_count": len(paths),
        "continuation_record_count": len(records),
        "exactly_one_s10_pair_count": len(pairs),
        "exactly_one_s10_r4_gap_groot_minus_qwen": sum(row["pair_r4_difference_groot_minus_qwen"] for row in pairs),
        "late_s10_path_count": len(late_rows),
        "full_cohort_r4_summary": cohort,
        "verified_continuation_cohort_lock_sha256": source_info["lock_sha256"],
        "inputs": source_info["input_receipts"],
        "analysis_script": file_receipt(Path(__file__).resolve()),
        "outputs": [file_receipt(path) for path in outputs],
        "reproduction": "python scripts/analysis/audit_aloha_full_horizon_560.py",
    }
    (OUT / "provenance_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"verified paths={len(paths)} continuations={len(records)} exactly-one-S10={len(pairs)} "
          f"R4 gap={sum(row['pair_r4_difference_groot_minus_qwen'] for row in pairs):+d} late-S10={len(late_rows)}")
    print(f"outputs: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
