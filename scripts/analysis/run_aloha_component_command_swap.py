"""Replay arm-only and gripper-only swaps on archived ALOHA S10 discordances.

This runner reuses saved fork states, cached 16x14 policy command chunks, and
the identical 16-action source continuation. It does not query a model or train.
Native and full donor-swap controls are rerun only to verify exact archived
per-step simulator-state and outcome parity before interpreting partial swaps.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

SOURCE = ROOT / "docs/analysis/aloha_donor_action_window"
SELECTION_DIR = SOURCE / "selection"
FOLLOWUP = SOURCE / "followup"
REPORT = SOURCE / "report"
OUT = ROOT / "docs/analysis/aloha_sustained_pickup/command_swap/run_v1"
MODELS = ("GR00T", "Qwen")
FACTORS = {
    "native": (),
    "full_8_action_swap": tuple(range(7, 14)),
    "arm_only": tuple(range(7, 13)),
    "gripper_only": (13,),
}
CHANNEL_NAMES = (
    "left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4", "left_joint_5", "left_joint_6",
    "left_gripper",
    "right_joint_1", "right_joint_2", "right_joint_3", "right_joint_4", "right_joint_5", "right_joint_6",
    "right_gripper",
)
CONTROL_FACTORS = ("native", "full_8_action_swap")
PREFIX_STEPS = 8
SUFFIX_STEPS = 16
TOTAL_STEPS = PREFIX_STEPS + SUFFIX_STEPS
S10_THRESHOLD = 10
ACTION_CHANNELS = 14
STATE_PARITY_ATOL = 0.0
SELECTION_MANIFEST = SELECTION_DIR / "selection_manifest.json"
FOLLOWUP_CANDIDATES = SELECTION_DIR / "followup_candidates.csv"
FOLLOWUP_MANIFEST = FOLLOWUP / "run_manifest.json"
FOLLOWUP_PILOT_MANIFEST = FOLLOWUP / "pilot_manifest.json"
FOLLOWUP_NATIVE = FOLLOWUP / "native_summary.csv"
FOLLOWUP_SWAPS = FOLLOWUP / "swap_summary.csv"
FOLLOWUP_STEPS = FOLLOWUP / "per_action.csv"
FOLLOWUP_SUMMARY = FOLLOWUP / "branch_summary.csv"
REPORT_README = REPORT / "README.md"
REPORT_MANIFEST = REPORT / "report_manifest.json"


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def array_sha(value) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps((array.shape, array.dtype.str), separators=(",", ":")).encode()
    return sha_bytes(header + array.tobytes())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def truth(value) -> bool:
    return value is True or str(value).strip().lower() == "true"


def branch_prefix(recipient, donor, factor: str) -> np.ndarray:
    recipient = np.asarray(recipient, dtype=np.float32)
    donor = np.asarray(donor, dtype=np.float32)
    if recipient.shape != (16, 14) or donor.shape != (16, 14):
        raise ValueError(f"expected two (16,14) chunks; got {recipient.shape} and {donor.shape}")
    if not np.isfinite(recipient).all() or not np.isfinite(donor).all():
        raise ValueError("cached action chunks must be finite")
    if factor not in FACTORS:
        raise ValueError(f"unknown branch factor {factor!r}")
    result = recipient[:PREFIX_STEPS].copy()
    changed = FACTORS[factor]
    if changed:
        result[:, list(changed)] = donor[:PREFIX_STEPS, list(changed)]
    unchanged = sorted(set(range(ACTION_CHANNELS)) - set(changed))
    if not np.array_equal(result[:, unchanged], recipient[:PREFIX_STEPS, unchanged]):
        raise RuntimeError(f"{factor} changed a recipient channel outside its mask")
    if changed and not np.array_equal(result[:, list(changed)], donor[:PREFIX_STEPS, list(changed)]):
        raise RuntimeError(f"{factor} did not copy the donor values on its full mask")
    return result


def branch_actions(recipient, donor, saved_suffix, factor: str) -> np.ndarray:
    suffix = np.asarray(saved_suffix, dtype=np.float32)
    if suffix.shape != (SUFFIX_STEPS, ACTION_CHANNELS) or not np.isfinite(suffix).all():
        raise ValueError(f"expected one finite saved (16,14) suffix, got {suffix.shape}")
    result = np.concatenate((branch_prefix(recipient, donor, factor), suffix), axis=0)
    if result.shape != (TOTAL_STEPS, ACTION_CHANNELS) or not np.isfinite(result).all():
        raise RuntimeError("branch must contain exactly eight prefix + sixteen saved continuation actions")
    if not np.array_equal(result[PREFIX_STEPS:], suffix):
        raise RuntimeError("branch changed the shared saved continuation")
    return result


def local_winner_group(native_by_model: dict[str, dict]) -> tuple[str, str]:
    statuses = {model: str(native_by_model[model]["primary_s10_status"]) for model in MODELS}
    if statuses["GR00T"] == "attained" and statuses["Qwen"] != "attained":
        return "GR00T", "GR00T only"
    if statuses["Qwen"] == "attained" and statuses["GR00T"] != "attained":
        return "Qwen", "Qwen only"
    raise ValueError(f"expected one local native S10 winner, got {statuses}")


def _resolve(relative: str) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


def _verify_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    actual = sha_file(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")
    return actual


def _control_rows_by_key(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    result = {}
    for row in rows:
        if row["branch_factor"] in CONTROL_FACTORS:
            key = row["case_id"], row["recipient_backbone"], row["branch_factor"]
            if key in result:
                raise ValueError(f"duplicate archived control branch: {key}")
            result[key] = row
    return result


def audit_sources() -> tuple[dict, list[dict[str, str]]]:
    for path in (SELECTION_MANIFEST, FOLLOWUP_CANDIDATES, FOLLOWUP_MANIFEST, FOLLOWUP_PILOT_MANIFEST,
                 FOLLOWUP_NATIVE, FOLLOWUP_SWAPS, FOLLOWUP_STEPS, FOLLOWUP_SUMMARY,
                 REPORT_README, REPORT_MANIFEST):
        if not path.is_file():
            raise FileNotFoundError(path)
    selection_manifest = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    run_manifest = json.loads(FOLLOWUP_MANIFEST.read_text(encoding="utf-8"))
    pilot_manifest = json.loads(FOLLOWUP_PILOT_MANIFEST.read_text(encoding="utf-8"))
    report_manifest = json.loads(REPORT_MANIFEST.read_text(encoding="utf-8"))
    if run_manifest.get("status") != "complete" or run_manifest.get("schema") != "aloha_donor_action_window_followup_v1":
        raise ValueError("archived follow-up manifest is not complete")
    if report_manifest.get("status") != "complete" or report_manifest.get("native_disagreement_count") != 29:
        raise ValueError("archived report manifest does not lock the expected 29 native disagreements")
    query_records = run_manifest.get("query_runtime", {}).get("query_records", {})
    pilot_query_records = pilot_manifest.get("query_runtime", {}).get("query_records", {})
    if (not query_records or pilot_manifest.get("status") != "pilot_complete"
            or pilot_manifest.get("schema") != "aloha_donor_action_window_followup_v1"
            or pilot_manifest.get("selection_sha256") != run_manifest.get("selection_sha256")):
        raise ValueError("archived run manifest lacks per-query prediction provenance")
    for relative, expected in report_manifest.get("inputs", {}).items():
        _verify_hash(ROOT / Path(relative.replace("\\", "/")), expected, "donor-window report input")
    for relative, metadata in report_manifest.get("outputs", {}).items():
        _verify_hash(REPORT / Path(relative.replace("\\", "/")), metadata["sha256"], "donor-window report output")
    for filename in ("native_summary.csv", "swap_summary.csv", "branch_summary.csv", "per_action.csv"):
        info = run_manifest.get("summary_outputs", {}).get(filename)
        if not info:
            raise ValueError(f"archived follow-up manifest lacks {filename} hash")
        _verify_hash(FOLLOWUP / filename, info["sha256"], f"archived follow-up {filename}")
    candidate_meta = selection_manifest.get("outputs", {}).get("followup_candidates.csv", {})
    if candidate_meta.get("sha256") != sha_file(FOLLOWUP_CANDIDATES):
        raise ValueError("candidate CSV differs from the frozen selection manifest")

    candidates = {row["case_id"]: row for row in read_csv(FOLLOWUP_CANDIDATES)
                  if row.get("followup_eligibility") == "eligible"}
    native_all = read_csv(FOLLOWUP_NATIVE)
    native_by_case: dict[str, dict[str, dict[str, str]]] = {}
    for row in native_all:
        native_by_case.setdefault(row["case_id"], {})[row["recipient_backbone"]] = row
    discordant_ids = sorted(
        case_id for case_id, rows in native_by_case.items()
        if set(rows) == set(MODELS)
        and truth(rows["GR00T"]["primary_s10_by_24"]) != truth(rows["Qwen"]["primary_s10_by_24"]))
    if len(discordant_ids) != 29 or any(case_id not in candidates for case_id in discordant_ids):
        raise ValueError(f"expected the archived 29 eligible native discordances; found {len(discordant_ids)}")
    if int(run_manifest.get("completed_native_disagreement_case_count", -1)) != len(discordant_ids):
        raise ValueError("follow-up manifest disagreement count differs from derived cohort")
    archived_full = _control_rows_by_key(read_csv(FOLLOWUP_SWAPS))
    all_steps = read_csv(FOLLOWUP_STEPS)
    all_summaries = read_csv(FOLLOWUP_SUMMARY)
    step_groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in all_steps:
        if row["branch_factor"] in CONTROL_FACTORS:
            step_groups.setdefault((row["case_id"], row["recipient_backbone"], row["branch_factor"]), []).append(row)
    summary_groups: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in all_summaries:
        if row["branch_factor"] in CONTROL_FACTORS:
            summary_groups[(row["case_id"], row["recipient_backbone"], row["branch_factor"])] = row

    lock_cases = []
    for case_id in discordant_ids:
        row = candidates[case_id]
        folder = FOLLOWUP / "cases" / case_id
        files = {name: folder / name for name in (
            "native_summary.json", "branch_summary.csv", "per_action.csv", "fork_input.json",
            "fork_input.npz", "commands_GR00T.npy", "commands_Qwen.npy",
            "commands_GR00T.json", "commands_Qwen.json", "shared_x0.npy", "shared_x0.json")}
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(f"archived case input missing: {path}")
        case_meta = json.loads(files["native_summary.json"].read_text(encoding="utf-8"))
        if (case_meta.get("selection_sha256") != run_manifest.get("selection_sha256")
                or case_meta.get("native_disagreement") is not True):
            raise ValueError(f"case-level native-discordance receipt mismatch: {case_id}")
        _verify_hash(files["branch_summary.csv"], case_meta["summary_sha256"], "case branch summary")
        _verify_hash(files["per_action.csv"], case_meta["per_action_sha256"], "case action trace")
        fork_meta = json.loads(files["fork_input.json"].read_text(encoding="utf-8"))
        _verify_hash(files["fork_input.npz"], fork_meta["fork_input_sha256"], "saved fork archive")
        if (fork_meta.get("selection_sha256") != run_manifest["selection_sha256"]
                or fork_meta.get("case_id") != case_id
                or int(fork_meta.get("fork_action_index_zero_based", -1)) != int(row["fork_action_index_zero_based"])):
            raise ValueError(f"fork metadata does not match the frozen candidate row: {case_id}")
        with np.load(files["fork_input.npz"], allow_pickle=False) as archive:
            required = {"integration_state", "image", "state", "common_suffix"}
            if not required.issubset(archive.files):
                raise ValueError(f"fork archive missing required arrays for {case_id}")
            fork_state = archive["integration_state"].copy()
            image = archive["image"].copy()
            agent_state = archive["state"].copy()
            suffix = archive["common_suffix"].copy()
        fork_hashes = {
            "fork_integration_state_sha256": array_sha(fork_state),
            "fork_simulator_state_sha256": fork_meta["fork_simulator_state_sha256"],
            "fork_image_sha256": array_sha(image),
            "fork_agent_state_sha256": array_sha(agent_state),
            "common_suffix_sha256": array_sha(suffix),
        }
        if (fork_hashes["fork_integration_state_sha256"] != fork_meta["fork_integration_state_sha256"]
                or fork_hashes["fork_image_sha256"] != fork_meta["image_sha256"]
                or fork_hashes["fork_agent_state_sha256"] != fork_meta["agent_state_sha256"]
                or fork_hashes["common_suffix_sha256"] != fork_meta["common_suffix_sha256"]):
            raise ValueError(f"captured fork arrays differ from their receipt: {case_id}")
        if fork_hashes["common_suffix_sha256"] != array_sha(suffix) or suffix.shape != (16, 14):
            raise ValueError(f"expected exactly one saved 16x14 suffix for {case_id}")
        residual = int(fork_meta["pre_fork_residual_table_free_donor_contact_streak"])
        if not 0 <= residual < S10_THRESHOLD:
            raise ValueError(f"invalid pre-fork residual S10 streak {residual}: {case_id}")
        if int(row["source_policy_sampling_seed"]) < 0:
            raise ValueError(f"invalid source sampling seed in {case_id}")

        commands_meta, commands_hashes, checkpoints, shared_noise = {}, {}, {}, set()
        query_source = {}
        command_arrays = {}
        for model in MODELS:
            metadata = json.loads(files[f"commands_{model}.json"].read_text(encoding="utf-8"))
            commands = np.load(files[f"commands_{model}.npy"], allow_pickle=False)
            query_key = f"{case_meta['case_key']}/{model}"
            query_record = query_records.get(query_key)
            source_manifest = "full_followup"
            if query_record is None:
                query_record = pilot_query_records.get(query_key)
                source_manifest = "pilot_followup"
            if not query_record:
                raise ValueError(f"archived run manifest lacks query record: {case_id}/{model}")
            if (commands.shape != (16, 14) or not np.isfinite(commands).all()
                    or metadata.get("case_key") != case_meta.get("case_key")
                    or metadata.get("selection_sha256") != run_manifest["selection_sha256"]
                    or metadata.get("backbone") != model
                    or array_sha(commands) != metadata.get("commands_sha256")
                    or query_record.get("commands_sha256") != array_sha(commands)
                    or any(query_record.get(field) != metadata.get(field) for field in (
                        "case_key", "selection_sha256", "backbone", "training_seed", "checkpoint_sha256",
                        "shared_x0_sha256", "input_image_sha256", "input_state_sha256",
                        "source_action_max_abs_error", "source_action_parity_pass"))):
                raise ValueError(f"cached {model} actions do not match their frozen receipt: {case_id}")
            query_source[model] = source_manifest
            if (metadata.get("input_image_sha256") != fork_meta["image_sha256"]
                    or metadata.get("input_state_sha256") != fork_meta["agent_state_sha256"]):
                raise ValueError(f"cached {model} prediction used a different fork input: {case_id}")
            commands_meta[model] = metadata
            command_arrays[model] = commands
            commands_hashes[model] = sha_file(files[f"commands_{model}.npy"])
            checkpoints[model] = metadata["checkpoint_sha256"]
            shared_noise.add(metadata["shared_x0_sha256"])
            if model == row["source_policy"] and (
                    not truth(metadata.get("source_action_parity_pass"))
                    or float(metadata.get("source_action_max_abs_error", float("inf"))) > 1e-4):
                raise ValueError(f"cached source policy fails the locked native prefix parity: {case_id}")
        shared_x0_meta = json.loads(files["shared_x0.json"].read_text(encoding="utf-8"))
        shared_x0 = np.load(files["shared_x0.npy"], allow_pickle=False)
        shared_x0_hash = array_sha(shared_x0)
        draw_info = shared_x0_meta.get("source_draw_info", {})
        source_replan_index = int(row["fork_action_index_zero_based"]) // PREFIX_STEPS
        if (shared_x0.shape != (16, 14) or shared_x0_meta.get("x0_sha256") != shared_x0_hash
                or shared_x0_meta.get("case_key") != case_meta.get("case_key")
                or shared_x0_meta.get("selection_sha256") != run_manifest["selection_sha256"]
                or int(shared_x0_meta.get("source_policy_sampling_seed", -1))
                != int(row["source_policy_sampling_seed"])
                or int(shared_x0_meta.get("source_replan_index", -1)) != source_replan_index
                or draw_info.get("draw_id") != "source"
                or int(draw_info.get("seed", -1)) != int(row["source_policy_sampling_seed"])
                or int(draw_info.get("draws_skipped_before_x0", -1)) != source_replan_index
                or tuple(draw_info.get("shape", ())) != (1, 16, 14)
                or draw_info.get("x0_sha256") != array_sha(shared_x0[None, ...])
                or len(shared_noise) != 1 or next(iter(shared_noise)) != shared_x0_hash):
            raise ValueError(f"cached model queries do not match their saved shared x0: {case_id}")
        if command_arrays["GR00T"].shape != command_arrays["Qwen"].shape:
            raise ValueError(f"recipient command shapes differ: {case_id}")

        local = native_by_case[case_id]
        local_winner, local_group = local_winner_group(local)
        archived_case_summaries = read_csv(files["branch_summary.csv"])
        archived_by_key = {(r["recipient_backbone"], r["branch_factor"]): r for r in archived_case_summaries}
        for model in MODELS:
            if (model, "native") not in archived_by_key or (model, "full_8_action_swap") not in archived_by_key:
                raise ValueError(f"native/full reciprocal controls missing for {case_id}/{model}")
            for factor in CONTROL_FACTORS:
                key = case_id, model, factor
                if key not in step_groups or len(step_groups[key]) != 24 or key not in summary_groups:
                    raise ValueError(f"archived 24-step control trace missing: {key}")
            if local[model]["primary_s10_status"] != archived_by_key[(model, "native")]["primary_s10_status"]:
                raise ValueError(f"aggregate and case native outcomes differ: {case_id}/{model}")
        loser = "Qwen" if local_winner == "GR00T" else "GR00T"
        winner_full = archived_by_key[(local_winner, "full_8_action_swap")]
        loser_full = archived_by_key[(loser, "full_8_action_swap")]
        if not (truth(winner_full["loss"]) and truth(loser_full["rescue"])):
            raise ValueError(f"archived full swap does not reciprocally transfer this local S10 outcome: {case_id}")

        trace_path = _resolve(row["source_trace_path"])
        _verify_hash(trace_path, row["source_trace_sha256"], "source action trace")
        lock_cases.append({
            "case_id": case_id, "training_seed": int(row["training_seed"]),
            "initial_state_id": int(row["initial_state_id"]),
            "reset_hash": row["source_reset_state_sha256"],
            "original_winner_560": row["source_policy"],
            "original_pickup_group_560": row["pickup_group_560"],
            "local_native_winner": local_winner, "local_native_winner_group": local_group,
            "local_native_status": {m: local[m]["primary_s10_status"] for m in MODELS},
            "local_native_s10_confirmation_branch_step": {
                m: local[m]["primary_s10_confirmation_branch_step_1based"] for m in MODELS},
            "training_coverage_group": row["training_coverage_group"],
            "source_policy": row["source_policy"],
            "fork_action_index_zero_based": int(row["fork_action_index_zero_based"]),
            "pre_fork_residual_table_free_donor_contact_streak": residual,
            "pre_fork_partial_s10_streak_active": residual > 0,
            **fork_hashes,
            "source_trace_path": row["source_trace_path"],
            "source_trace_sha256": row["source_trace_sha256"],
            "source_trace_episode_index": int(row["source_trace_episode_index"]),
            "source_trace_member_prefix": row["source_trace_member_prefix"],
            "source_policy_sampling_seed": int(row["source_policy_sampling_seed"]),
            "environment_seed": int(row["environment_seed"]),
            "checkpoint_sha256_by_model": checkpoints,
            "commands_sha256_by_model": {m: commands_meta[m]["commands_sha256"] for m in MODELS},
            "command_file_sha256_by_model": commands_hashes,
            "shared_x0_sha256": next(iter(shared_noise)),
            "shared_x0_file_sha256": sha_file(files["shared_x0.npy"]),
            "shared_x0_metadata_sha256": sha_file(files["shared_x0.json"]),
            "query_record_source_by_model": query_source,
            "archived_case_summary_sha256": sha_file(files["branch_summary.csv"]),
            "archived_case_steps_sha256": sha_file(files["per_action.csv"]),
            "archived_native_summary": {
                m: archived_by_key[(m, "native")] for m in MODELS},
            "archived_full_swap_summary": {
                m: archived_by_key[(m, "full_8_action_swap")] for m in MODELS},
        })

    reset_hashes = {row["reset_hash"] for row in lock_cases}
    if len(reset_hashes) != 27:
        raise ValueError(f"expected 27 unique physical reset hashes for 29 seed-reset cases, got {len(reset_hashes)}")
    input_hashes = {
        "selection_manifest_sha256": sha_file(SELECTION_MANIFEST),
        "candidate_csv_sha256": sha_file(FOLLOWUP_CANDIDATES),
        "followup_manifest_sha256": sha_file(FOLLOWUP_MANIFEST),
        "followup_pilot_manifest_sha256": sha_file(FOLLOWUP_PILOT_MANIFEST),
        "native_summary_sha256": sha_file(FOLLOWUP_NATIVE),
        "swap_summary_sha256": sha_file(FOLLOWUP_SWAPS),
        "branch_summary_sha256": sha_file(FOLLOWUP_SUMMARY),
        "per_action_sha256": sha_file(FOLLOWUP_STEPS),
        "report_readme_sha256": sha_file(REPORT_README),
        "report_manifest_sha256": sha_file(REPORT_MANIFEST),
    }
    lock = {
        "schema": "aloha_component_command_swap_input_lock_v1",
        "status": "locked_for_archived_action_replay",
        "purpose": "reciprocal arm-only and gripper-only first-eight-action swaps on the 29 archived same-state native S10 discordances",
        "training_performed": False, "new_policy_inference_performed": False,
        "new_benchmark_rollout": False,
        "source_case_count": 29, "unique_physical_reset_hash_count": 27,
        "source_candidate_count": int(run_manifest["eligible_comparisons"]),
        "source_native_disagreement_count": int(run_manifest["completed_native_disagreement_case_count"]),
        "action_protocol": {
            "predicted_chunk_steps": 16, "executed_prefix_steps": PREFIX_STEPS,
            "same_saved_continuation_steps": SUFFIX_STEPS, "total_steps_per_branch": TOTAL_STEPS,
            "factors": {name: list(indices) for name, indices in FACTORS.items()},
            "dim_0_6": "recipient commands preserved in every factor",
            "arm_only": "replace action dimensions 7 through 12 inclusive (Python slice 7:13); retain recipient gripper dimension 13",
            "gripper_only": "replace action dimension 13 only; retain recipient arm dimensions 7 through 12",
            "full_8_action_swap": "control: replace dimensions 7 through 13 inclusive, matching archived reciprocal donor swap",
        },
        "s10_endpoint": "ten consecutive steps of table-free right donor-finger/cube contact, with pre-fork residual streak carried for primary endpoint",
        "fresh_postfork_endpoint": "same ten-step test reset to zero at fork, reported separately and never called a fresh pickup unless attained",
        "control_parity_rule": "rerun native and full swap controls from the same saved fork; each of 24 per-step integration-state hashes, contact/table/reward/lift events and summary outcomes must match the archived controls exactly before component branches are interpreted",
        "inputs_sha256": input_hashes,
        "selection_sha256": run_manifest["selection_sha256"],
        "cases": lock_cases,
    }
    return lock, [candidates[cid] for cid in discordant_ids]


def build_summary_record(row, case, recipient: str, donor: str, factor: str,
                         action_sequence: np.ndarray, suffix_sha: str, commands_meta: dict,
                         local_winner: str, local_group: str, residual: int,
                         summary: dict, steps: list[dict], native_status: str,
                         selection_sha: str) -> tuple[dict, list[dict]]:
    import importlib
    legacy = importlib.import_module("scripts.analysis.run_aloha_donor_action_window_followup")
    record = legacy.summary_record(row, case, recipient, factor, summary, steps)
    command_meta = commands_meta[recipient]
    donor_sha = commands_meta[donor]["commands_sha256"] if donor else ""
    record.update({
        "selection_sha256": selection_sha,
        "local_native_winner": local_winner,
        "local_native_winner_group": local_group,
        "recipient_is_local_native_winner": recipient == local_winner,
        "original_560_winner_matches_local_native_winner": row["source_policy"] == local_winner,
        "pre_fork_residual_table_free_donor_contact_streak": residual,
        "pre_fork_partial_s10_streak_active": residual > 0,
        "primary_s10_onset_predates_or_is_at_fork": summary["primary_s10_onset_predates_or_is_at_fork"],
        "new_postfork_only_s10_status": summary["new_postfork_only_s10_status"],
        "new_postfork_only_s10_by_24": summary["new_postfork_only_s10_by_24"],
        "new_postfork_only_s10_confirmation_source_step_1based": summary[
            "new_postfork_only_s10_confirmation_source_step_1based"],
        "recipient_native_status": native_status,
        "rescue": native_status != "attained" and summary["primary_s10_status"] == "attained",
        "loss": native_status == "attained" and summary["primary_s10_status"] != "attained",
        "donor_backbone": donor,
        "changed_action_indices_zero_based": json.dumps(list(FACTORS[factor]), separators=(",", ":")),
        "changed_channel_names": json.dumps(
            [CHANNEL_NAMES[index] for index in FACTORS[factor]], separators=(",", ":")),
        "branch_prefix_sha256": array_sha(action_sequence[:PREFIX_STEPS]),
        "executed_action_sequence_sha256": array_sha(action_sequence),
        "recipient_command_chunk_sha256": command_meta["commands_sha256"],
        "donor_command_chunk_sha256": donor_sha,
        "common_saved_suffix_sha256": suffix_sha,
        "action_chunk_predicted_steps": 16, "action_prefix_executed_steps": 8,
        "common_continuation_executed_steps": 16,
        "policy_inference_performed": False, "alternate_commands_are_cached": True,
    })
    step_rows = []
    running_primary = residual
    running_fresh = 0
    for index, step in enumerate(steps):
        out = legacy.step_record(row, case, recipient, factor, step)
        hit = bool(step["right_donor_finger_cube_contact"] and not step["cube_table_contact"])
        running_primary = running_primary + 1 if hit else 0
        running_fresh = running_fresh + 1 if hit else 0
        out.update({
            "selection_sha256": selection_sha,
            "phase": "swapped_or_native_prefix" if index < PREFIX_STEPS else "same_saved_16_action_continuation",
            "geometric_lift": bool(step["geometric_lift"]),
            "left_receiver_finger_cube_contact": bool(step["left_receiver_finger_cube_contact"]),
            "table_free_donor_contact": hit,
            "primary_s10_streak_count_after_step": running_primary,
            "fresh_postfork_s10_streak_count_after_step": running_fresh,
            "pre_fork_residual_table_free_donor_contact_streak": residual,
            "local_native_winner_group": local_group,
            "local_native_winner": local_winner,
            "recipient_is_local_native_winner": recipient == local_winner,
            "reset_hash": row["source_reset_state_sha256"],
            "fork_action_index_zero_based": int(row["fork_action_index_zero_based"]),
            "pre_step_source_action_index_zero_based": int(row["fork_action_index_zero_based"]) + index,
            "recipient_command_chunk_sha256": command_meta["commands_sha256"],
            "donor_command_chunk_sha256": donor_sha,
            "branch_prefix_sha256": array_sha(action_sequence[:PREFIX_STEPS]),
            "common_saved_suffix_sha256": suffix_sha,
        })
        step_rows.append(out)
    return record, step_rows


def compare_summary(replayed: dict, archived: dict) -> list[str]:
    fields = (
        "primary_s10_status", "primary_s10_by_24", "primary_s10_confirmation_branch_step_1based",
        "new_postfork_only_s10_status", "max_table_free_donor_contact_streak",
        "first_streak_break_reason", "first_donor_contact_step_1based",
        "first_geometric_lift_step_1based", "first_exact_R2_step_1based",
        "first_exact_R4_step_1based",
    )
    mismatches = []
    for field in fields:
        actual = replayed.get(field)
        expected = archived.get(field)
        # CSV writes nullable numeric/event fields as an empty cell, while the
        # in-memory replay uses None. Treat those two encodings as equivalent.
        if actual is None and expected == "" or actual == "" and expected is None:
            continue
        if str(actual) != str(expected):
            mismatches.append(f"summary:{field}:{actual!r}!={expected!r}")
    try:
        actual_clearance = float(replayed["max_cube_bottom_clearance_observed_m"])
        expected_clearance = float(archived["max_cube_bottom_clearance_observed_m"])
        if actual_clearance != expected_clearance:
            mismatches.append("summary:max_cube_bottom_clearance_observed_m")
    except (TypeError, ValueError):
        if replayed.get("max_cube_bottom_clearance_observed_m") != archived.get("max_cube_bottom_clearance_observed_m"):
            mismatches.append("summary:max_cube_bottom_clearance_observed_m")
    return mismatches


def compare_control_steps(current: list[dict], archived: list[dict]) -> dict:
    if len(current) != TOTAL_STEPS or len(archived) != TOTAL_STEPS:
        return {"pass": False, "reason": f"wrong step count: current={len(current)} archived={len(archived)}"}
    state_match = contact_match = table_match = reward_match = lift_match = 0
    first_mismatch = ""
    for new, old in zip(current, archived):
        if int(new["branch_step_1based"]) != int(old["branch_step_1based"]):
            first_mismatch = f"step-index:{new['branch_step_1based']}"
            break
        state_ok = new["integration_state_sha256"] == old["integration_state_sha256"]
        contact_ok = truth(new["right_donor_finger_cube_contact"]) == truth(old["right_donor_finger_cube_contact"])
        table_ok = truth(new["cube_table_contact"]) == truth(old["cube_table_contact"])
        reward_ok = int(new["reward"]) == int(old["reward"])
        old_lift = (truth(old["right_donor_finger_cube_contact"]) and not truth(old["cube_table_contact"])
                    and float(old["cube_bottom_clearance_m"]) >= 0.02)
        lift_ok = bool(new["geometric_lift"]) == old_lift
        state_match += state_ok
        contact_match += contact_ok
        table_match += table_ok
        reward_match += reward_ok
        lift_match += lift_ok
        if not all((state_ok, contact_ok, table_ok, reward_ok, lift_ok)) and not first_mismatch:
            first_mismatch = f"step-{new['branch_step_1based']}:state={state_ok},contact={contact_ok},table={table_ok},reward={reward_ok},lift={lift_ok}"
    passed = not first_mismatch and all(value == TOTAL_STEPS for value in
                                        (state_match, contact_match, table_match, reward_match, lift_match))
    return {"pass": passed, "step_count": TOTAL_STEPS, "integration_state_exact_steps": state_match,
            "donor_contact_parity_steps": contact_match, "cube_table_contact_parity_steps": table_match,
            "reward_parity_steps": reward_match, "geometric_lift_parity_steps": lift_match,
            "first_mismatch": first_mismatch}


def create_lock() -> dict:
    lock, _ = audit_sources()
    return lock


def run(output: Path) -> None:
    from scripts.analysis import aloha_same_state_branches as branch
    from scripts.analysis import run_aloha_donor_action_window_followup as legacy
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from configs.registry import get_config

    lock_path = output / "input_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"run requires the preflight lock: {lock_path}")
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    current, selected_rows = audit_sources()
    if locked != current:
        raise ValueError("source cohort or cached actions changed after the input lock was written")
    if any(path.name != "input_lock.json" for path in output.iterdir()):
        raise FileExistsError("refusing to overwrite a partial/completed run_v1 output")
    candidate_by_id = {row["case_id"]: row for row in selected_rows}
    native_by_case: dict[str, dict[str, dict[str, str]]] = {}
    for row in read_csv(FOLLOWUP_NATIVE):
        if row["case_id"] in candidate_by_id:
            native_by_case.setdefault(row["case_id"], {})[row["recipient_backbone"]] = row
    case_lock = {row["case_id"]: row for row in locked["cases"]}
    cfg = get_config("aloha", "exp05")
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    trace_cache: dict[str, dict] = {}
    branch_summaries, per_action_rows, parity_rows = [], [], []
    try:
        for case_id in sorted(candidate_by_id):
            row = candidate_by_id[case_id]
            locked_case = case_lock[case_id]
            folder = FOLLOWUP / "cases" / case_id
            with np.load(folder / "fork_input.npz", allow_pickle=False) as archive:
                fork_state = archive["integration_state"].copy()
                suffix = archive["common_suffix"].copy()
            commands = {model: np.load(folder / f"commands_{model}.npy", allow_pickle=False)
                        for model in MODELS}
            commands_meta = {model: json.loads((folder / f"commands_{model}.json").read_text(encoding="utf-8"))
                             for model in MODELS}
            suffix_sha = array_sha(suffix)
            trace_key = str(_resolve(row["source_trace_path"]).resolve())
            if trace_key not in trace_cache:
                trace_cache[trace_key] = legacy.load_cached_trace(row)
            trace = trace_cache[trace_key]
            fork_meta = json.loads((folder / "fork_input.json").read_text(encoding="utf-8"))
            case = legacy.make_branch_case(row)
            residual = int(locked_case["pre_fork_residual_table_free_donor_contact_streak"])
            case["_replayed_pre_fork_residual_s10"] = residual
            case["_replayed_source_s10_confirmation"] = None
            case["pre_fork_residual_table_free_donor_contact_streak"] = residual
            case["fork_integration_state_sha256"] = fork_meta["fork_integration_state_sha256"]
            case["fork_simulator_state_sha256"] = fork_meta["fork_simulator_state_sha256"]
            case["fork_resized_image_sha256"] = fork_meta["image_sha256"]
            case["fork_agent_state_sha256"] = fork_meta["agent_state_sha256"]
            case["source_S10_confirmation_action"] = None
            local_winner, local_group = locked_case["local_native_winner"], locked_case["local_native_winner_group"]

            cached_branches: dict[tuple[str, str], tuple[dict, list[dict], np.ndarray]] = {}
            # Re-run the archived native and full-swap controls first. Component
            # effects are not written or interpreted unless every control passes.
            for recipient in MODELS:
                donor = "Qwen" if recipient == "GR00T" else "GR00T"
                for factor in CONTROL_FACTORS:
                    sequence = branch_actions(commands[recipient], commands[donor], suffix, factor)
                    raw_steps, terminated = legacy.run_from_saved_fork(
                        branch, env, case, trace, fork_state, sequence, recipient, f"{factor}_{donor}")
                    if terminated or len(raw_steps) != TOTAL_STEPS:
                        raise RuntimeError(f"control branch ended early: {case_id}/{recipient}/{factor}")
                    summary = branch.summarize(raw_steps, residual,
                                               int(row["fork_action_index_zero_based"]), None, TOTAL_STEPS)
                    archived_steps = [r for r in read_csv(folder / "per_action.csv")
                                      if r["recipient_backbone"] == recipient and r["branch_factor"] == factor]
                    archived_summary_rows = [r for r in read_csv(folder / "branch_summary.csv")
                                             if r["recipient_backbone"] == recipient and r["branch_factor"] == factor]
                    if len(archived_summary_rows) != 1:
                        raise ValueError(f"archived control summary is not unique: {case_id}/{recipient}/{factor}")
                    parity = compare_control_steps(raw_steps, archived_steps)
                    summary_record = legacy.summary_record(row, case, recipient, factor, summary, raw_steps)
                    summary_mismatches = compare_summary(summary_record, archived_summary_rows[0])
                    parity["summary_outcome_parity"] = not summary_mismatches
                    parity["summary_mismatches"] = json.dumps(summary_mismatches)
                    parity_rows.append({"case_id": case_id, "training_seed": int(row["training_seed"]),
                                        "initial_state_id": int(row["initial_state_id"]),
                                        "reset_hash": row["source_reset_state_sha256"],
                                        "recipient_backbone": recipient, "branch_factor": factor,
                                        "archived_step_sha256": locked_case["archived_case_steps_sha256"],
                                        "replayed_step_count": len(raw_steps),
                                        "archived_suffix_sha256": locked_case["common_suffix_sha256"],
                                        "replayed_suffix_sha256": suffix_sha,
                                        **parity})
                    if not parity["pass"] or summary_mismatches:
                        raise RuntimeError(f"native/full archived-control parity failed: {case_id}/{recipient}/{factor}: {parity}")
                    cached_branches[recipient, factor] = (summary_record, raw_steps, sequence)

            # Run the two component masks reciprocally on the same fork and
            # same saved suffix; this only branches cached commands.
            for recipient in MODELS:
                donor = "Qwen" if recipient == "GR00T" else "GR00T"
                for factor in ("arm_only", "gripper_only"):
                    sequence = branch_actions(commands[recipient], commands[donor], suffix, factor)
                    raw_steps, terminated = legacy.run_from_saved_fork(
                        branch, env, case, trace, fork_state, sequence, recipient, f"{factor}_{donor}")
                    if terminated or len(raw_steps) != TOTAL_STEPS:
                        raise RuntimeError(f"component branch ended early: {case_id}/{recipient}/{factor}")
                    summary = branch.summarize(raw_steps, residual,
                                               int(row["fork_action_index_zero_based"]), None, TOTAL_STEPS)
                    native_status = cached_branches[recipient, "native"][0]["primary_s10_status"]
                    record, steps = build_summary_record(
                        row, case, recipient, donor, factor, sequence, suffix_sha, commands_meta,
                        local_winner, local_group, residual, summary, raw_steps, native_status,
                        locked["selection_sha256"])
                    branch_summaries.append(record)
                    per_action_rows.extend(steps)

            # Persist the exact control rows and their trace too, so visual
            # comparisons can use one uniform table without rejoining archives.
            for recipient in MODELS:
                donor = "Qwen" if recipient == "GR00T" else "GR00T"
                for factor in CONTROL_FACTORS:
                    summary_record, raw_steps, sequence = cached_branches[recipient, factor]
                    summary = branch.summarize(raw_steps, residual,
                                               int(row["fork_action_index_zero_based"]), None, TOTAL_STEPS)
                    native_status = cached_branches[recipient, "native"][0]["primary_s10_status"]
                    record, steps = build_summary_record(
                        row, case, recipient, donor if factor == "full_8_action_swap" else "",
                        factor, sequence, suffix_sha, commands_meta, local_winner, local_group,
                        residual, summary, raw_steps, native_status, locked["selection_sha256"])
                    branch_summaries.append(record)
                    per_action_rows.extend(steps)
            print(f"[{case_id}] controls parity passed; local winner={local_group}; residual={residual}", flush=True)
    finally:
        env.close()

    # Factor summary is descriptive over 29 seed-reset comparisons, with the
    # physical-reset count kept visible because two reset IDs recur across seeds.
    effect_rows = []
    for factor in ("full_8_action_swap", "arm_only", "gripper_only"):
        factor_rows = [row for row in branch_summaries if row["branch_factor"] == factor]
        per_case = {}
        for row in factor_rows:
            per_case.setdefault(row["case_id"], {})[row["recipient_backbone"]] = row
        local_loser_rescues = local_winner_losses = reciprocal = 0
        by_group_counts = {group: {"cases": 0, "rescues": 0, "losses": 0, "reciprocal": 0}
                           for group in ("GR00T only", "Qwen only")}
        for cid, recipients in per_case.items():
            if set(recipients) != set(MODELS):
                raise RuntimeError(f"incomplete reciprocal factor outcomes: {factor}/{cid}")
            winner = recipients["GR00T"]["local_native_winner"]
            loser = "Qwen" if winner == "GR00T" else "GR00T"
            rescue = bool(recipients[loser]["rescue"])
            loss = bool(recipients[winner]["loss"])
            local_loser_rescues += rescue
            local_winner_losses += loss
            reciprocal += rescue and loss
            group = recipients[winner]["local_native_winner_group"]
            by_group_counts[group]["cases"] += 1
            by_group_counts[group]["rescues"] += rescue
            by_group_counts[group]["losses"] += loss
            by_group_counts[group]["reciprocal"] += rescue and loss
        effect_rows.append({
            "branch_factor": factor, "native_disagreement_cases": len(per_case),
            "seed_reset_case_count": len(per_case),
            "unique_physical_reset_hash_count": len({r["reset_hash"] for r in factor_rows}),
            "local_loser_rescued_n": local_loser_rescues,
            "local_winner_lost_n": local_winner_losses,
            "reciprocal_transfer_n": reciprocal,
            "local_gr00t_only_cases": by_group_counts["GR00T only"]["cases"],
            "local_gr00t_only_rescues": by_group_counts["GR00T only"]["rescues"],
            "local_gr00t_only_losses": by_group_counts["GR00T only"]["losses"],
            "local_qwen_only_cases": by_group_counts["Qwen only"]["cases"],
            "local_qwen_only_rescues": by_group_counts["Qwen only"]["rescues"],
            "local_qwen_only_losses": by_group_counts["Qwen only"]["losses"],
        })
    if len(branch_summaries) != 29 * len(MODELS) * len(FACTORS):
        raise RuntimeError(f"branch summary row count wrong: {len(branch_summaries)}")
    if len(per_action_rows) != 29 * len(MODELS) * len(FACTORS) * TOTAL_STEPS:
        raise RuntimeError(f"per-action row count wrong: {len(per_action_rows)}")
    if len(parity_rows) != 29 * len(MODELS) * len(CONTROL_FACTORS) or not all(r["pass"] and r["summary_outcome_parity"] for r in parity_rows):
        raise RuntimeError("not all native/full control parity checks passed")

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "branch_summary.csv", branch_summaries)
    write_csv(output / "per_action.csv", per_action_rows)
    write_csv(output / "control_parity.csv", parity_rows)
    write_csv(output / "factor_effect_summary.csv", effect_rows)
    readme = build_readme(locked, effect_rows, parity_rows)
    (output / "README.md").write_text(readme, encoding="utf-8")
    manifest = {
        "schema": "aloha_component_command_swap_run_v1", "status": "complete",
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "input_lock_sha256": sha_file(lock_path),
        "source_selection_sha256": locked["selection_sha256"],
        "seed_reset_case_count": 29, "unique_physical_reset_hash_count": 27,
        "branch_count": len(branch_summaries), "per_action_row_count": len(per_action_rows),
        "branch_factor_counts": {factor: sum(row["branch_factor"] == factor for row in branch_summaries)
                                  for factor in FACTORS},
        "cached_policy_predictions_reused": True, "policy_inference_performed": False,
        "training_performed": False, "new_benchmark_rollout": False,
        "simulator_branches_are_archived_action_replays": True,
        "native_full_control_branch_count": len(parity_rows),
        "native_full_control_parity_pass_count": sum(bool(row["pass"] and row["summary_outcome_parity"])
                                                       for row in parity_rows),
        "native_full_control_per_step_state_parity_count": sum(row["integration_state_exact_steps"]
                                                               for row in parity_rows),
        "native_full_control_per_step_event_reward_lift_parity_count": sum(
            row["donor_contact_parity_steps"] == TOTAL_STEPS
            and row["cube_table_contact_parity_steps"] == TOTAL_STEPS
            and row["reward_parity_steps"] == TOTAL_STEPS
            and row["geometric_lift_parity_steps"] == TOTAL_STEPS for row in parity_rows),
        "summary_outputs": {
            name: {"sha256": sha_file(output / name), "size_bytes": (output / name).stat().st_size}
            for name in ("branch_summary.csv", "per_action.csv", "control_parity.csv",
                         "factor_effect_summary.csv", "README.md")},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "gymnasium": importlib.metadata.version("gymnasium"),
                    "mujoco": importlib.metadata.version("mujoco")},
        "factor_effect_summary": effect_rows,
    }
    write_json(output / "run_manifest.json", manifest)
    print(f"completed {len(branch_summaries)} branches; control parity {manifest['native_full_control_parity_pass_count']}/{len(parity_rows)}", flush=True)


def build_readme(lock: dict, effect_rows: list[dict], parity_rows: list[dict]) -> str:
    lines = ["# ALOHA arm-only and gripper-only command swaps", "",
             "This is a bounded follow-up on archived same-state branches. It reuses the existing 29 native 24-action S10 discordances, both cached 16-step model predictions, and the exact same saved 16-action continuation for every branch. It does not run model inference, train a model, or create a new benchmark policy rollout. The simulator is replayed from the archived fork to verify controls and test the component swaps.", "",
             "## Population and labels", "",
             "The cohort contains 29 seed-reset cases from the 192 archived same-state replays. These cases have opposite local native S10 outcomes. They correspond to 27 unique physical reset hashes because two positions recur under different training seeds; the 29 cases are not 29 independent physical positions. `original_winner_560` remains separate from `local_native_winner_group`, which is assigned from the two native 24-action outcomes at this fork.", "",
             "Each fork has a carried partial S10 streak of 0–9 steps when present. The primary S10 endpoint carries that saved streak forward. The `new_postfork_only_s10_status` field resets it to zero and reports whether the branch produced ten new table-free donor-finger contact actions. A carried-forward success is not described as a fresh pickup.", "",
             "## Branches", "",
             "Every case has both recipient directions for four factors: native control; the archived full right-arm-plus-gripper swap; right-arm-only swap of dimensions 7–12; and right-gripper-only swap of dimension 13. Dimensions 0–6 always stay with the recipient. The first eight commands use the cached policy chunks; actions 9–24 always use the identical saved source suffix. No alternate model actions are inferred during this run.", "",
             "## Control validation", "",
             f"The runner replayed {len(parity_rows)} native/full control branches. Each must match its archived branch on all 24 integration-state hashes, donor contact, cube/table contact, reward and geometric-lift steps, plus S10/lift summary outcomes before component branches can be interpreted. See `control_parity.csv` for per-case comparisons.", "",
             "## Oriented outcomes", "",
             "`rescue` means the locally native-losing recipient reaches the carry-forward S10 endpoint after receiving the other head's selected commands. `loss` means the locally native-winning recipient misses it after that swap. `factor_effect_summary.csv` counts local-loser rescues, local-winner losses and reciprocal transfers by component. These are interventions on selected cached action commands, not a causal isolation of frozen VLM features.", "",
             "| Factor | Rescues | Losses | Reciprocal transfers | Seed-reset cases | Unique physical reset hashes |", "|---|---:|---:|---:|---:|---:|"]
    for row in effect_rows:
        lines.append(f"| {row['branch_factor']} | {row['local_loser_rescued_n']} | {row['local_winner_lost_n']} | {row['reciprocal_transfer_n']} | {row['seed_reset_case_count']} | {row['unique_physical_reset_hash_count']} |")
    lines += ["", "## Files", "",
              "- `branch_summary.csv`: one row for each case × recipient × factor, with original 560-action winner and local 24-action winner kept separate.",
              "- `per_action.csv`: all 24 steps, including right-donor contact, receiver contact, cube/table contact, geometric lift, cube clearance, reward, integration-state hash, and carried/fresh S10 streak counts.",
              "- `control_parity.csv`: exact archived-versus-replayed native/full control checks.",
              "- `input_lock.json`: the hash-pinned 29-case cohort, source fork states, cached commands and saved continuations.",
              "- `run_manifest.json`: artifact hashes, runtime, protocol status and aggregate counts.", "",
              "## Reproduction", "",
              "Run the read-only audit/lock step with `python scripts/analysis/run_aloha_component_command_swap.py --preflight`; then run `python scripts/analysis/run_aloha_component_command_swap.py --run`. The run refuses to overwrite a nonempty output directory.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.preflight:
        lock = create_lock()
        output.mkdir(parents=True, exist_ok=True)
        lock_path = output / "input_lock.json"
        if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise FileExistsError(f"existing lock differs from current source inputs: {lock_path}")
        if any(path.name != "input_lock.json" for path in output.iterdir()):
            raise FileExistsError(f"preflight refuses to mix with existing run outputs: {output}")
        write_json(lock_path, lock)
        print(f"locked {lock['source_case_count']} seed-reset cases from {lock['unique_physical_reset_hash_count']} physical reset hashes")
    else:
        run(output)


if __name__ == "__main__":
    main()
