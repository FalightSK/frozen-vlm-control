"""Replay saved ALOHA pickup disagreements at a locked near-S10 fork.

The script rebuilds the selected state from saved reset/action traces, queries
both frozen native heads with the source trajectory's explicit noise draw,
and runs same-state native and reciprocal command-window branches. It does not
train models or extend benchmark episodes beyond the saved action archive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

SELECTION_DIR = ROOT / "docs/analysis/aloha_donor_action_window/selection"
SELECTION = SELECTION_DIR / "followup_candidates.csv"
SELECTION_MANIFEST = SELECTION_DIR / "selection_manifest.json"
DISCOVERY_DIR = ROOT / "docs/analysis/aloha_donor_action_window/discovery"
DISCOVERY = DISCOVERY_DIR / "decision.json"
OUT = ROOT / "docs/analysis/aloha_donor_action_window/followup"
PRIOR_BRANCHES = ROOT / "docs/analysis/aloha_pickup_stages/branches_v5_deduplicated_v1/branch_summary.csv"
RUNNABLE_LOCK = ROOT / "docs/analysis/aloha_pickup_stages/runnable_v5/runnable_lock.json"
DISPATCH_MANIFEST = ROOT / "docs/analysis/aloha_pickup_stages/query_v5_shape_repair_v1/dispatch_manifest.json"
PROTOCOL_LOCK = ROOT / "docs/analysis/aloha_matched_action_probe/protocol_lock.json"

HEADS = {"GR00T": "groot", "Qwen": "qwen3vl"}
MODEL_CONFIGS = {"GR00T": "exp05", "Qwen": "exp06"}
WINDOWS = {
    "full_8_action_swap": (0, 8),
    "actions_1_4": (0, 4),
    "actions_5_8": (4, 8),
}
DONOR_CHANNELS = tuple(range(7, 14))
PILOT_PER_WINNER_SEED = 2


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps((array.shape, array.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def case_key(row: dict) -> str:
    return f"s{int(row['training_seed'])}_start{int(row['initial_state_id'])}_{row['source_policy']}"


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def original_winner(row: dict) -> str:
    group = str(row.get("pickup_group_560", ""))
    if group == "Only GR00T picked up":
        return "GR00T"
    if group == "Only Qwen picked up":
        return "Qwen"
    raise ValueError(f"Expected one-policy-only 560-action candidate, got {group!r}")


def eligible_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if row.get("followup_eligibility") == "eligible"]


def expected_fork_action_index(onset_action_1based: int) -> int:
    if onset_action_1based < 1:
        raise ValueError(f"S10 onset must be a positive 1-based action, got {onset_action_1based}")
    return ((onset_action_1based - 1) // 8) * 8


def pilot_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in eligible_rows(rows):
        grouped.setdefault((original_winner(row), int(row["training_seed"])), []).append(row)
    selected = []
    for key in sorted(grouped):
        ordered = sorted(grouped[key], key=lambda row: int(row["initial_state_id"]))
        selected.extend(ordered[:PILOT_PER_WINNER_SEED])
    return selected


def apply_window(recipient: np.ndarray, donor: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    recipient = np.asarray(recipient, dtype=np.float32)
    donor = np.asarray(donor, dtype=np.float32)
    if recipient.shape != (16, 14) or donor.shape != (16, 14):
        raise ValueError(f"Expected two 16x14 action chunks, got {recipient.shape} and {donor.shape}")
    start, stop = window
    if not (0 <= start < stop <= 8):
        raise ValueError(f"Invalid donor action window: {window}")
    result = recipient[:8].copy()
    result[start:stop, DONOR_CHANNELS] = donor[start:stop, DONOR_CHANNELS]
    if not np.array_equal(result[:, [i for i in range(14) if i not in DONOR_CHANNELS]],
                          recipient[:8, [i for i in range(14) if i not in DONOR_CHANNELS]]):
        raise RuntimeError("Donor-window swap changed a receiving-side command")
    expected = recipient[:8].copy()
    expected[start:stop, DONOR_CHANNELS] = donor[start:stop, DONOR_CHANNELS]
    if not np.array_equal(result, expected):
        raise RuntimeError("Donor-window swap differs from the exact masked replacement")
    return result


def run_from_saved_fork(legacy, env, case: dict, trace: dict, fork_state: np.ndarray,
                       actions: np.ndarray, model_tag: str, draw_id: str) -> tuple[list[dict], bool]:
    # The native Gymnasium TimeLimit wrapper must be reset before stepping,
    # even though the simulator state is then restored to the saved fork.
    env.reset(seed=int(case["environment_seed"]))
    return legacy.run_actions(env, case, trace, fork_state, actions, 8, model_tag, draw_id)


def longest_table_free_streak(rows: list[dict]) -> int:
    longest = current = 0
    for row in rows:
        if row["table_free_donor_contact"]:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def first_streak_break_reason(rows: list[dict]) -> str:
    started = False
    for row in rows:
        contact = bool(row["right_donor_finger_cube_contact"])
        table = bool(row["cube_table_contact"])
        if contact and not table:
            started = True
        elif started:
            if table and contact:
                return "cube_table_recontact"
            if table:
                return "cube_table_recontact_and_donor_contact_lost"
            if not contact:
                return "donor_finger_contact_lost"
            return "other_contact_break"
    return "no_table_free_donor_contact" if not started else "no_break_within_24_actions"


def excluded_reset_ids() -> set[int]:
    summary = read_csv(PRIOR_BRANCHES)
    starts = {int(row["initial_state_id"]) for row in summary}
    if len(starts) != 10:
        raise ValueError(f"Expected ten previously inspected reset positions, found {len(starts)}")
    return starts


def validate_inputs() -> tuple[list[dict[str, str]], dict, dict, str, str]:
    for path in (SELECTION, SELECTION_MANIFEST, DISCOVERY, PRIOR_BRANCHES,
                 RUNNABLE_LOCK, DISPATCH_MANIFEST, PROTOCOL_LOCK):
        if not path.is_file():
            raise FileNotFoundError(path)
    rows = read_csv(SELECTION)
    selection_manifest = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    discovery = json.loads(DISCOVERY.read_text(encoding="utf-8"))
    selection_output = selection_manifest.get("outputs", {}).get("followup_candidates.csv", {})
    if selection_output.get("sha256") != sha_file(SELECTION):
        raise ValueError("Candidate CSV hash differs from the frozen selection manifest")
    if int(selection_manifest.get("candidate_comparisons", -1)) != len(rows):
        raise ValueError("Selection manifest and candidate CSV row counts disagree")
    if int(selection_manifest.get("eligible_comparisons_after_prior_reset_exclusion", -1)) != len(eligible_rows(rows)):
        raise ValueError("Selection manifest and candidate eligibility rows disagree")
    if len({(int(row["training_seed"]), int(row["initial_state_id"])) for row in rows}) != 233:
        raise ValueError("Follow-up candidate rows must be unique by training seed and reset")
    excluded = excluded_reset_ids()
    for row in rows:
        onset_text = row.get("source_s10_onset_action", "")
        fork_text = row.get("fork_action_index_zero_based", "")
        expected_fork = None
        if onset_text:
            expected_fork = expected_fork_action_index(int(onset_text))
            if fork_text and int(fork_text) != expected_fork:
                raise ValueError(f"Fork is not the latest 8-action boundary strictly before S10: {row['case_id']}")
        if row.get("followup_eligibility") == "eligible" and expected_fork is None:
            raise ValueError(f"Eligible case lacks an S10 onset/fork: {row['case_id']}")
        is_excluded = int(row["initial_state_id"]) in excluded
        recorded = str(row.get("previously_inspected_reset_excluded", "")).lower() == "true"
        if is_excluded != recorded:
            raise ValueError(f"Prior-reset exclusion mismatch: {row['case_id']}")
        if row.get("followup_eligibility") == "eligible" and is_excluded:
            raise ValueError(f"Previously inspected reset entered follow-up: {row['case_id']}")
        if row.get("followup_eligibility") == "eligible":
            available = int(row["source_trace_steps"]) - int(expected_fork)
            if available < 24:
                raise ValueError(f"Eligible case lacks a 24-action archived suffix: {row['case_id']}")
    if discovery.get("status") != "complete" or discovery.get("followup_windows") != ["actions_1_4", "actions_5_8"]:
        raise ValueError("Discovery decision did not lock both action windows for follow-up")
    for relpath, expected in discovery.get("outputs", {}).items():
        path = DISCOVERY_DIR / relpath
        if not path.is_file() or sha_file(path) != expected:
            raise ValueError(f"Discovery output hash mismatch: {path}")
    selection_sha = sha_file(SELECTION)
    discovery_sha = sha_file(DISCOVERY)
    return rows, selection_manifest, discovery, selection_sha, discovery_sha


def case_output_dir(row: dict[str, str]) -> Path:
    return OUT / "cases" / safe_name(case_key(row))


def load_trace_arrays(row: dict[str, str], cache: dict[str, dict]) -> dict:
    path = Path(row["source_trace_path"])
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.resolve())
    expected_sha = row["source_trace_sha256"]
    if key not in cache:
        if not path.is_file() or sha_file(path) != expected_sha:
            raise ValueError(f"Source trace hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as archive:
            cache[key] = {name: np.asarray(archive[name]).copy() for name in archive.files}
    elif sha_file(path) != expected_sha:
        raise ValueError(f"Cached source trace no longer matches selection: {path}")
    archive = cache[key]
    index = int(row["source_trace_episode_index"])
    prefix = row["source_trace_member_prefix"]
    if index >= len(archive["initial_state_ids"]) or int(archive["initial_state_ids"][index]) != int(row["initial_state_id"]):
        raise ValueError(f"Trace episode index does not identify selected reset: {row['case_id']}")
    if prefix != f"ep{index:04d}_":
        raise ValueError(f"Unexpected trace member prefix for {row['case_id']}")
    trace = {name: archive[f"{prefix}{name}"] for name in ("state", "next_state", "action", "reward")}
    if len(trace["action"]) != int(row["source_trace_steps"]):
        raise ValueError(f"Trace horizon differs from the selector: {row['case_id']}")
    return trace


def make_branch_case(row: dict[str, str]) -> dict:
    winner = original_winner(row)
    source = row["source_policy"]
    if source != winner:
        raise ValueError(f"Saved action source is not the 560-action pickup winner: {row['case_id']}")
    fork = int(row["fork_action_index_zero_based"])
    confirmation = int(row["source_s10_confirmation_action"])
    return {
        "case_id": row["case_id"],
        "split": "full_horizon_followup",
        "phase": "before_first_s10_streak",
        "selection_cell": f"{winner}/{row['training_coverage_group']}/{row['original_s10_timing']}",
        "pair_outcome": row["pickup_group_560"],
        "training_seed": int(row["training_seed"]),
        "initial_state_id": int(row["initial_state_id"]),
        "source_policy": source,
        "source_backbone": source,
        "source_reset_state_sha256": row["source_reset_state_sha256"],
        "source_reset_raw_image_sha256": row["source_reset_raw_image_sha256"],
        "source_trace_path": row["source_trace_path"],
        "source_trace_sha256": row["source_trace_sha256"],
        "environment_seed": int(row["environment_seed"]),
        "policy_sampling_seed": int(row["source_policy_sampling_seed"]),
        "source_replan_index": fork // 8,
        "fork_action_index_zero_based": fork,
        "source_S10_confirmation_action": confirmation,
        "source_action_chunk_sha256": None,
        "source_native_action_prefix_sha256": None,
        "pre_fork_residual_table_free_donor_contact_streak": None,
        "source_s10_onset_action": int(row["source_s10_onset_action"]),
        "source_s10_confirmation_action": confirmation,
        "noise_draw_id": "source_reconstructed",
    }


def prepare_case_inputs(rows: list[dict[str, str]], selection_sha: str) -> list[dict]:
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from configs.registry import get_config
    from data.aloha import resize_frame
    from scripts.analysis import aloha_same_state_branches as branch

    cfg = get_config("aloha", "exp05")
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    trace_cache: dict[str, dict] = {}
    prepared = []
    try:
        for row in rows:
            if row.get("followup_eligibility") != "eligible":
                continue
            folder = case_output_dir(row)
            input_path = folder / "fork_input.npz"
            meta_path = folder / "fork_input.json"
            if input_path.is_file() and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("selection_sha256") != selection_sha or meta.get("case_key") != case_key(row):
                    raise ValueError(f"Prepared fork input belongs to another selection: {case_key(row)}")
                if sha_file(input_path) != meta.get("fork_input_sha256"):
                    raise ValueError(f"Prepared fork input hash mismatch: {case_key(row)}")
                prepared.append(row)
                continue

            trace = load_trace_arrays(row, trace_cache)
            branch_case = make_branch_case(row)
            fork = branch_case["fork_action_index_zero_based"]
            if fork % 8 != 0 or fork + 24 > len(trace["action"]):
                raise ValueError(f"Invalid archived fork boundary or continuation: {row['case_id']}")
            obs, _ = env.reset(seed=branch_case["environment_seed"])
            physics = env.unwrapped._env.physics
            if branch._mujoco_state_sha256(physics.data) != branch_case["source_reset_state_sha256"]:
                raise RuntimeError(f"Source reset-state replay mismatch: {row['case_id']}")
            if branch._observation_image_sha256(obs["pixels"]["top"]) != branch_case["source_reset_raw_image_sha256"]:
                raise RuntimeError(f"Source reset-image replay mismatch: {row['case_id']}")
            residual = 0
            first_confirmation = None
            for step in range(fork):
                if not np.allclose(np.asarray(obs["agent_pos"], np.float32), trace["state"][step], atol=1e-6, rtol=0):
                    raise RuntimeError(f"Source pre-action state mismatch at {step + 1}: {row['case_id']}")
                obs, reward, terminated, truncated, _ = env.step(np.asarray(trace["action"][step], np.float32))
                if (int(reward) != int(trace["reward"][step]) or not np.allclose(
                        np.asarray(obs["agent_pos"], np.float32), trace["next_state"][step], atol=1e-6, rtol=0)):
                    raise RuntimeError(f"Source action/state/reward mismatch at {step + 1}: {row['case_id']}")
                donor, _receiver, table = branch.contact_row(physics.model, physics.data)
                residual = residual + 1 if donor and not table else 0
                if residual == 10 and first_confirmation is None:
                    first_confirmation = step + 1
                if terminated or truncated:
                    raise RuntimeError(f"Source trajectory ended before selected fork: {row['case_id']}")
            if first_confirmation is not None or residual >= 10:
                raise RuntimeError(f"Selected fork is at/after the source S10 onset: {row['case_id']}")
            image = np.asarray(resize_frame(np.asarray(obs["pixels"]["top"]),
                                            cfg.aloha_img_w, cfg.aloha_img_h), dtype=np.uint8).copy()
            state = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            fork_state = branch.integration_state(physics.model, physics.data)
            branch_case["_replayed_pre_fork_residual_s10"] = int(residual)
            branch_case["_replayed_source_s10_confirmation"] = None
            branch_case["pre_fork_residual_table_free_donor_contact_streak"] = int(residual)
            source_chunk = np.asarray(trace["action"][fork:fork + 8], dtype=np.float32).copy()
            suffix = np.asarray(trace["action"][fork + 8:fork + 24], dtype=np.float32).copy()
            if source_chunk.shape != (8, 14) or suffix.shape != (16, 14):
                raise RuntimeError(f"Expected saved 8+16 action windows: {row['case_id']}")
            branch_case["source_action_chunk_sha256"] = array_sha(source_chunk)
            branch_case["source_native_action_prefix_sha256"] = array_sha(source_chunk)

            # Verify the original 24-action continuation and that it reaches
            # the selected saved S10 confirmation at the recorded action.
            first_confirmation = None
            streak = residual
            confirmation_action = int(row["source_s10_confirmation_action"])
            for step in range(fork, fork + 24):
                if not np.allclose(np.asarray(obs["agent_pos"], np.float32),
                                   trace["state"][step], atol=1e-6, rtol=0):
                    raise RuntimeError(f"Source continuation pre-action state mismatch at {step + 1}: {row['case_id']}")
                obs, reward, terminated, truncated, _ = env.step(np.asarray(trace["action"][step], np.float32))
                if (int(reward) != int(trace["reward"][step]) or not np.allclose(
                        np.asarray(obs["agent_pos"], np.float32), trace["next_state"][step], atol=1e-6, rtol=0)):
                    raise RuntimeError(f"Source continuation state/reward mismatch at {step + 1}: {row['case_id']}")
                donor, _receiver, table = branch.contact_row(physics.model, physics.data)
                streak = streak + 1 if donor and not table else 0
                if streak == 10 and first_confirmation is None:
                    first_confirmation = step + 1
                if (terminated or truncated) and step + 1 < fork + 24:
                    raise RuntimeError(f"Source continuation ended before 24 actions: {row['case_id']}")
            if first_confirmation != confirmation_action:
                raise RuntimeError(f"Replayed source S10 confirmation differs for {row['case_id']}: "
                                   f"{first_confirmation} != {confirmation_action}")
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(input_path, image=image, state=state, integration_state=fork_state,
                                source_native_action_prefix=source_chunk, common_suffix=suffix)
            meta = {
                "schema": "aloha_donor_action_window_fork_input_v1",
                "case_key": case_key(row), "case_id": row["case_id"],
                "selection_sha256": selection_sha,
                "reset_state_sha256": branch_case["source_reset_state_sha256"],
                "source_trace_path": row["source_trace_path"],
                "source_trace_sha256": row["source_trace_sha256"],
                "source_trace_episode_index": int(row["source_trace_episode_index"]),
                "fork_action_index_zero_based": fork,
                "source_S10_confirmation_action": branch_case["source_S10_confirmation_action"],
                "pre_fork_residual_table_free_donor_contact_streak": residual,
                "fork_simulator_state_sha256": branch._mujoco_state_sha256(physics.data),
                "fork_integration_state_sha256": array_sha(fork_state),
                "image_sha256": array_sha(image), "agent_state_sha256": array_sha(state),
                "source_native_action_prefix_sha256": array_sha(source_chunk),
                "common_suffix_sha256": array_sha(suffix),
                "fork_input_sha256": sha_file(input_path),
                "source_action_parity_expected_policy": row["source_policy"],
            }
            write_json(meta_path, meta)
            prepared.append(row)
    finally:
        env.close()
    return prepared


def load_model_runtime() -> tuple[object, object]:
    """Load the already installed, hash-pinned HF compatibility overlay."""
    import importlib.metadata
    protocol = json.loads(PROTOCOL_LOCK.read_text(encoding="utf-8"))
    overlay = protocol["transformers_overlay"]
    root = Path(overlay["source_root"]).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Locked Transformers overlay missing: {root}")
    deterministic = json.loads(RUNNABLE_LOCK.read_text(encoding="utf-8"))["deterministic_inference_protocol"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = deterministic["cublas_workspace_config"]
    from scripts.analysis.query_aloha_native_dispatches_overlay import load_package
    hub = load_package(root, "huggingface_hub")
    metadata_version = importlib.metadata.version

    def selected_version(name: str) -> str:
        if name.lower().replace("_", "-") == "huggingface-hub":
            return str(hub.__version__)
        return metadata_version(name)

    importlib.metadata.version = selected_version
    transformers = load_package(root, "transformers")
    os.environ["ACTION_OMNI_HF_OVERLAY_ROOT"] = root.as_posix()
    import torch
    expected = {"transformers": overlay["transformers_version"],
                "huggingface_hub": overlay["huggingface_hub_version"], "torch": overlay["torch_version"]}
    actual = {"transformers": str(transformers.__version__),
              "huggingface_hub": str(hub.__version__), "torch": str(torch.__version__)}
    if actual != expected:
        raise RuntimeError(f"Pinned model runtime mismatch: expected={expected}, actual={actual}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the native VLA head queries")
    return torch, (hub, transformers, root)


def query_heads(rows: list[dict[str, str]], selection_sha: str, native_query) -> dict[str, dict]:
    import torch
    native = native_query
    runnable = json.loads(RUNNABLE_LOCK.read_text(encoding="utf-8"))
    dispatch_manifest = json.loads(DISPATCH_MANIFEST.read_text(encoding="utf-8"))
    native.verify_code_pins(runnable)
    overlay = native.verify_overlay_runtime(runnable)
    assets = native.branch.verify_model_asset_provenance(runnable)
    deterministic = native.enable_deterministic_inference(runnable)
    seeds = {int(row["training_seed"]) for row in rows}
    preflight = native.checkpoint_config_preflight(runnable, seeds)
    if not preflight.get("normalization_stats_common_across_all_model_seeds"):
        raise RuntimeError("Checkpoint preflight failed the normalization parity check")
    expected_checkpoints = dispatch_manifest["checkpoint_sha256_by_model_seed"]
    query_records = {}
    todo = [row for row in rows if not (case_output_dir(row) / "native_summary.json").is_file()]
    per_case_noise = {}
    for backbone, backbone_name in HEADS.items():
        for seed in sorted(seeds):
            matching = [row for row in todo if int(row["training_seed"]) == seed]
            if not matching:
                continue
            print(f"[native-query] {backbone} seed {seed}: {len(matching)} cases", flush=True)
            vlm, head, cfg, result = native.flow.probe.load_modules("aloha", backbone_name, seed, "cuda")
            checkpoint_sha = result["checkpoint_sha256"]
            if checkpoint_sha != expected_checkpoints[f"{seed}/{backbone}"]:
                raise RuntimeError(f"Checkpoint hash differs from locked query archive: {seed}/{backbone}")
            stats_key = f"{seed}/{backbone}"
            state_stats_sha, action_stats_sha = native.branch.assert_normalization_stats(cfg, runnable, stats_key)
            signature = native.branch.non_backbone_config_signature(cfg)
            if (cfg.task_text != runnable["common_fixed_task_text"]
                    or signature != runnable["common_non_backbone_config_signature"]
                    or (int(cfg.action_horizon), int(cfg.action_dim), int(cfg.num_flow_steps),
                        int(cfg.inference_horizon)) != (16, 14, 3, 8)):
                raise RuntimeError(f"Native model configuration differs from the locked ALOHA setup: {seed}/{backbone}")
            for row in matching:
                key = case_key(row)
                folder = case_output_dir(row)
                input_path = folder / "fork_input.npz"
                input_meta = json.loads((folder / "fork_input.json").read_text(encoding="utf-8"))
                if input_meta.get("selection_sha256") != selection_sha or sha_file(input_path) != input_meta.get("fork_input_sha256"):
                    raise RuntimeError(f"Fork input lock/hash mismatch: {key}")
                with np.load(input_path, allow_pickle=False) as z:
                    image, state, source_prefix = (z["image"].copy(), z["state"].copy(),
                                                    z["source_native_action_prefix"].copy())
                noise_path = folder / "shared_x0.npy"
                noise_meta_path = folder / "shared_x0.json"
                if noise_path.is_file() and noise_meta_path.is_file():
                    noise = np.load(noise_path, allow_pickle=False)
                    noise_meta = json.loads(noise_meta_path.read_text(encoding="utf-8"))
                    sample_sha = array_sha(noise)
                    batch_sha = array_sha(noise[None, ...])
                    recorded_sha = noise_meta.get("x0_sha256")
                    if noise_meta.get("selection_sha256") != selection_sha or recorded_sha not in (sample_sha, batch_sha):
                        raise RuntimeError(f"Shared noise lock/hash mismatch: {key}")
                    noise_case = make_branch_case(row)
                    rebuilt_x0, noise_info = native.explicit_x0(
                        noise_case, {"draw_id": "source"}, cfg, "cuda")
                    rebuilt_noise = rebuilt_x0[0].detach().float().cpu().numpy().copy()
                    if array_sha(rebuilt_noise) != sample_sha:
                        raise RuntimeError(f"Archived shared noise differs from its source seed: {key}")
                    if recorded_sha != sample_sha:
                        # An earlier interrupted attempt recorded the batched
                        # (1,16,14) digest while storing one (16,14) sample.
                        # Verify that legacy digest above, then normalize it.
                        noise_meta["legacy_batched_x0_sha256"] = recorded_sha
                        noise_meta["x0_sha256"] = sample_sha
                        noise_meta["x0_shape"] = list(noise.shape)
                        noise_meta["source_draw_info"] = noise_info
                        write_json(noise_meta_path, noise_meta)
                    x0 = torch.from_numpy(np.asarray(noise, dtype=np.float32)).unsqueeze(0).to("cuda")
                else:
                    noise_case = make_branch_case(row)
                    x0, noise_info = native.explicit_x0(noise_case, {"draw_id": "source"}, cfg, "cuda")
                    noise = x0[0].detach().float().cpu().numpy().copy()
                    np.save(noise_path, noise)
                    noise_meta = {"schema": "aloha_donor_action_window_shared_x0_v1",
                                  "selection_sha256": selection_sha,
                                  "case_key": key, "source_policy_sampling_seed": int(row["source_policy_sampling_seed"]),
                                  "source_replan_index": int(row["fork_action_index_zero_based"]) // 8,
                                  "origin": "reconstructed original source-policy sampling draw",
                                  "x0_sha256": array_sha(noise), "x0_shape": list(noise.shape),
                                  "source_draw_info": noise_info}
                    write_json(noise_meta_path, noise_meta)
                    x0 = torch.from_numpy(noise).unsqueeze(0).to("cuda")
                prior_noise = per_case_noise.get(key)
                x0_sha = array_sha(x0[0].detach().float().cpu().numpy())
                if prior_noise is not None and prior_noise != x0_sha:
                    raise RuntimeError(f"GR00T/Qwen did not share identical explicit noise: {key}")
                per_case_noise[key] = x0_sha
                from PIL import Image
                pil = Image.fromarray(image, mode="RGB")
                tokens, image_mask, _valid_mask = native.flow.probe.encode(vlm, [pil], [str(cfg.task_text)], "cuda")
                state_norm = native.flow.normalize_state("aloha", state, cfg)
                state_t = torch.from_numpy(state_norm).unsqueeze(0).to("cuda")
                with torch.no_grad():
                    sampled, randn_calls = native.flow.native_sample_with_x0(
                        head, tokens, state_t, image_mask.bool(), int(cfg.num_flow_steps), x0)
                if randn_calls != 1:
                    raise RuntimeError(f"Expected exactly one explicit noise draw: {key}/{backbone}")
                raw = sampled[0].detach().float().cpu().numpy().copy()
                commands = native.flow.native_commands("aloha", raw[None, ...], cfg)[0].astype(np.float32, copy=True)
                if commands.shape != (16, 14) or not np.isfinite(commands).all():
                    raise RuntimeError(f"Invalid native command chunk: {key}/{backbone}")
                command_path = folder / f"commands_{backbone}.npy"
                np.save(command_path, commands)
                max_error = None
                parity = None
                if row["source_policy"] == backbone:
                    max_error = float(np.max(np.abs(commands[:8] - source_prefix)))
                    parity = max_error <= float(runnable.get("source_action_parity_tolerance", 1e-4))
                    if not parity:
                        raise RuntimeError(f"Saved source prediction parity failed for {key}: max error {max_error}")
                meta = {"case_key": key, "selection_sha256": selection_sha,
                        "backbone": backbone, "training_seed": seed,
                        "checkpoint_sha256": checkpoint_sha,
                        "commands_sha256": array_sha(commands),
                        "shared_x0_sha256": x0_sha,
                        "input_image_sha256": array_sha(image), "input_state_sha256": array_sha(state),
                        "normalized_state_sha256": array_sha(state_norm),
                        "state_normalization_stats_sha256": state_stats_sha,
                        "action_denormalization_stats_sha256": action_stats_sha,
                        "source_action_max_abs_error": max_error,
                        "source_action_parity_pass": parity}
                write_json(folder / f"commands_{backbone}.json", meta)
                query_records[f"{key}/{backbone}"] = meta
            del head, vlm
            torch.cuda.empty_cache()
    return {"query_records": query_records, "config_preflight": preflight,
            "model_asset_verification": assets, "overlay_runtime": overlay,
            "deterministic_inference": deterministic, "paired_noise_hashes": per_case_noise}


def branch_case(row: dict[str, str], case_input: dict, legacy) -> tuple[list[dict], list[dict]]:
    folder = case_output_dir(row)
    with np.load(folder / "fork_input.npz", allow_pickle=False) as z:
        fork_state = z["integration_state"].copy()
        suffix = z["common_suffix"].copy()
    predictions = {backbone: np.load(folder / f"commands_{backbone}.npy", allow_pickle=False)
                   for backbone in HEADS}
    case = make_branch_case(row)
    input_meta = json.loads((folder / "fork_input.json").read_text(encoding="utf-8"))
    case["fork_integration_state_sha256"] = input_meta["fork_integration_state_sha256"]
    case["fork_simulator_state_sha256"] = input_meta["fork_simulator_state_sha256"]
    case["fork_resized_image_sha256"] = input_meta["image_sha256"]
    case["fork_agent_state_sha256"] = input_meta["agent_state_sha256"]
    case["pre_fork_residual_table_free_donor_contact_streak"] = input_meta[
        "pre_fork_residual_table_free_donor_contact_streak"]
    case["_replayed_pre_fork_residual_s10"] = case["pre_fork_residual_table_free_donor_contact_streak"]
    case["_replayed_source_s10_confirmation"] = None
    case["source_S10_confirmation_action"] = None
    env = case_input["env"]
    summaries, steps = [], []
    native_summaries = {}
    for backbone in HEADS:
        actions = np.concatenate((predictions[backbone][:8], suffix), axis=0).astype(np.float32)
        rows, terminated = run_from_saved_fork(legacy, env, case, case_input["trace"],
                                               fork_state, actions, backbone, "shared_source_x0")
        summary = legacy.summarize(rows, int(case["_replayed_pre_fork_residual_s10"]),
                                   int(case["fork_action_index_zero_based"]), None, 24)
        rec = summary_record(row, case, backbone, "native", summary, rows)
        summaries.append(rec)
        native_summaries[backbone] = rec
        for action_row in rows:
            steps.append(step_record(row, case, backbone, "native", action_row))

    if native_summaries["GR00T"]["primary_s10_status"] != native_summaries["Qwen"]["primary_s10_status"]:
        for recipient, donor in (("GR00T", "Qwen"), ("Qwen", "GR00T")):
            for factor, window in WINDOWS.items():
                swapped_prefix = apply_window(predictions[recipient], predictions[donor], window)
                actions = np.concatenate((swapped_prefix, suffix), axis=0).astype(np.float32)
                branch_rows, terminated = run_from_saved_fork(
                    legacy, env, case, case_input["trace"], fork_state, actions,
                    recipient, f"{factor}_{donor}")
                result = legacy.summarize(branch_rows, int(case["_replayed_pre_fork_residual_s10"]),
                                          int(case["fork_action_index_zero_based"]), None, 24)
                rec = summary_record(row, case, recipient, factor, result, branch_rows)
                baseline = native_summaries[recipient]["primary_s10_status"]
                rec["rescue"] = baseline != "attained" and result["primary_s10_status"] == "attained"
                rec["loss"] = baseline == "attained" and result["primary_s10_status"] != "attained"
                rec["recipient_native_status"] = baseline
                summaries.append(rec)
                for action_row in branch_rows:
                    steps.append(step_record(row, case, recipient, factor, action_row))
    return summaries, steps


def summary_record(row: dict[str, str], case: dict, recipient: str, factor: str,
                   summary: dict, steps: list[dict]) -> dict:
    return {
        "case_id": row["case_id"], "training_seed": int(row["training_seed"]),
        "initial_state_id": int(row["initial_state_id"]),
        "reset_hash": row["source_reset_state_sha256"],
        "original_winner_560": original_winner(row),
        "pickup_group_560": row["pickup_group_560"],
        "training_coverage_group": row["training_coverage_group"],
        "nearest_training_demo_distance_m": row["nearest_training_demo_distance_m"],
        "original_s10_timing": row["original_s10_timing"],
        "source_policy": row["source_policy"],
        "fork_action_index_zero_based": int(row["fork_action_index_zero_based"]),
        "recipient_backbone": recipient, "branch_factor": factor,
        "primary_s10_status": summary["primary_s10_status"],
        "primary_s10_by_24": summary["primary_s10_by_24"],
        "primary_s10_confirmation_branch_step_1based": summary[
            "primary_s10_confirmation_branch_step_1based"],
        "new_postfork_only_s10_status": summary["new_postfork_only_s10_status"],
        "max_table_free_donor_contact_streak": longest_table_free_streak(steps),
        "first_streak_break_reason": first_streak_break_reason(steps),
        "first_donor_contact_step_1based": summary["first_donor_contact_step_1based"],
        "first_geometric_lift_step_1based": summary["first_geometric_lift_step_1based"],
        "first_exact_R2_step_1based": summary["first_exact_R2_step_1based"],
        "first_exact_R4_step_1based": summary["first_exact_R4_step_1based"],
        "max_cube_bottom_clearance_observed_m": summary["max_cube_bottom_clearance_observed_m"],
    }


def step_record(row: dict[str, str], case: dict, recipient: str, factor: str, step: dict) -> dict:
    return {
        "case_id": row["case_id"], "training_seed": int(row["training_seed"]),
        "initial_state_id": int(row["initial_state_id"]),
        "reset_hash": row["source_reset_state_sha256"],
        "original_winner_560": original_winner(row),
        "training_coverage_group": row["training_coverage_group"],
        "original_s10_timing": row["original_s10_timing"],
        "recipient_backbone": recipient, "branch_factor": factor,
        "branch_step_1based": step["branch_step_1based"],
        "source_step_1based": step["source_step_1based"],
        "right_donor_finger_cube_contact": step["right_donor_finger_cube_contact"],
        "cube_table_contact": step["cube_table_contact"],
        "table_free_donor_contact": step["table_free_donor_contact"],
        "cube_xyz_m": step["cube_xyz_m"],
        "cube_height_gain_from_fork_m": step["cube_height_gain_from_fork_m"],
        "cube_bottom_clearance_m": step["cube_bottom_clearance_m"],
        "cube_minus_donor_finger_xyz_m": step["cube_minus_donor_finger_xyz_m"],
        "relative_cube_donor_motion_from_fork_m": step["relative_cube_donor_motion_from_fork_m"],
        "action_dim13_target": step["action_dim13_target"],
        "pre_state_dim13": step["pre_state_dim13"],
        "reward": step["reward"], "integration_state_sha256": step["integration_state_sha256"],
    }


def load_cached_trace(row: dict[str, str]) -> dict:
    path = Path(row["source_trace_path"])
    if not path.is_absolute():
        path = ROOT / path
    expected = row["source_trace_sha256"]
    if not path.is_file() or sha_file(path) != expected:
        raise ValueError(f"Source action trace changed after fork preparation: {path}")
    with np.load(path, allow_pickle=False) as archive:
        prefix = row["source_trace_member_prefix"]
        index = int(row["source_trace_episode_index"])
        if int(archive["initial_state_ids"][index]) != int(row["initial_state_id"]):
            raise ValueError(f"Cached trace start differs: {row['case_id']}")
        return {name: np.asarray(archive[f"{prefix}{name}"]).copy()
                for name in ("state", "next_state", "action", "reward")}


def run_simulation(rows: list[dict[str, str]], selection_sha: str) -> tuple[list[dict], list[dict]]:
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from configs.registry import get_config
    from scripts.analysis import aloha_same_state_branches as branch

    cfg = get_config("aloha", "exp05")
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    summaries, all_steps = [], []
    trace_cache: dict[str, dict] = {}
    try:
        for row in rows:
            folder = case_output_dir(row)
            summary_path = folder / "native_summary.json"
            if summary_path.is_file():
                stored = json.loads(summary_path.read_text(encoding="utf-8"))
                if stored.get("selection_sha256") != selection_sha:
                    raise ValueError(f"Native branch result has stale selection: {row['case_id']}")
                continue
            input_path = folder / "fork_input.npz"
            if not input_path.is_file():
                raise FileNotFoundError(f"No prepared fork input: {input_path}")
            trace_key = str((ROOT / row["source_trace_path"]).resolve())
            if trace_key not in trace_cache:
                trace_cache[trace_key] = load_cached_trace(row)
            trace = trace_cache[trace_key]
            with np.load(input_path, allow_pickle=False) as z:
                fork_state = z["integration_state"].copy()
                image = z["image"].copy()
                state = z["state"].copy()
                suffix = z["common_suffix"].copy()
            meta = json.loads((folder / "fork_input.json").read_text(encoding="utf-8"))
            if (meta.get("selection_sha256") != selection_sha
                    or meta.get("fork_input_sha256") != sha_file(input_path)
                    or array_sha(fork_state) != meta.get("fork_integration_state_sha256")
                    or array_sha(image) != meta.get("image_sha256")
                    or array_sha(state) != meta.get("agent_state_sha256")):
                raise ValueError(f"Fork input provenance check failed: {row['case_id']}")
            case_input = {"env": env, "trace": trace}
            case = make_branch_case(row)
            case["_replayed_pre_fork_residual_s10"] = int(meta[
                "pre_fork_residual_table_free_donor_contact_streak"])
            case["_replayed_source_s10_confirmation"] = None
            case["pre_fork_residual_table_free_donor_contact_streak"] = case[
                "_replayed_pre_fork_residual_s10"]
            case["fork_integration_state_sha256"] = meta["fork_integration_state_sha256"]
            case["fork_simulator_state_sha256"] = meta["fork_simulator_state_sha256"]
            case["fork_resized_image_sha256"] = meta["image_sha256"]
            case["fork_agent_state_sha256"] = meta["agent_state_sha256"]
            case["source_S10_confirmation_action"] = None
            # branch.run_actions checks the restored snapshot hashes and starts
            # Gymnasium's time limit at the archived fork position.
            case_rows, case_steps = branch_case(row, case_input, branch)
            for record in case_rows:
                record["selection_sha256"] = selection_sha
            for step in case_steps:
                step["selection_sha256"] = selection_sha
            native_rows = [record for record in case_rows if record["branch_factor"] == "native"]
            if len(native_rows) != 2:
                raise RuntimeError(f"Expected exactly two native branches: {row['case_id']}")
            write_csv(folder / "per_action.csv", case_steps)
            write_csv(folder / "branch_summary.csv", case_rows)
            write_json(summary_path, {"schema": "aloha_donor_action_window_native_case_v1",
                                      "case_key": case_key(row), "selection_sha256": selection_sha,
                                      "native_branch_count": 2,
                                      "native_disagreement": native_rows[0]["primary_s10_status"]
                                      != native_rows[1]["primary_s10_status"],
                                      "summary_sha256": sha_file(folder / "branch_summary.csv"),
                                      "per_action_sha256": sha_file(folder / "per_action.csv")})
            summaries.extend(case_rows)
            all_steps.extend(case_steps)
            print(f"[branch] {case_key(row)} native="
                  f"{native_rows[0]['primary_s10_status']}/{native_rows[1]['primary_s10_status']} "
                  f"swap_branches={len(case_rows) - 2}", flush=True)
    finally:
        env.close()
    # Rebuild aggregate outputs from all case-level results for resumability.
    summaries, all_steps = collect_completed(rows, selection_sha)
    return summaries, all_steps


def collect_completed(rows: list[dict[str, str]], selection_sha: str) -> tuple[list[dict], list[dict]]:
    summaries, steps = [], []
    for row in rows:
        folder = case_output_dir(row)
        path = folder / "native_summary.json"
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("selection_sha256") != selection_sha:
            raise ValueError(f"Completed result belongs to another selection: {row['case_id']}")
        summary_path, steps_path = folder / "branch_summary.csv", folder / "per_action.csv"
        if sha_file(summary_path) != meta["summary_sha256"] or sha_file(steps_path) != meta["per_action_sha256"]:
            raise ValueError(f"Completed case output hash mismatch: {row['case_id']}")
        summaries.extend(read_csv(summary_path))
        steps.extend(read_csv(steps_path))
    if summaries:
        write_csv(OUT / "branch_summary.csv", summaries)
        write_csv(OUT / "per_action.csv", steps)
        write_csv(OUT / "native_summary.csv", [row for row in summaries if row["branch_factor"] == "native"])
        write_csv(OUT / "swap_summary.csv", [row for row in summaries if row["branch_factor"] != "native"])
    return summaries, steps


def build_run_manifest(rows: list[dict[str, str]], selection_sha: str, discovery_sha: str,
                       phase: str, query_meta: dict | None = None) -> dict:
    eligible = eligible_rows(rows)
    completed = [row for row in eligible if (case_output_dir(row) / "native_summary.json").is_file()]
    native = []
    for row in completed:
        summary_path = case_output_dir(row) / "branch_summary.csv"
        native.extend(r for r in read_csv(summary_path) if r["branch_factor"] == "native")
    completed_keys = {case_key(row) for row in completed}
    complete_run = len(completed) == len(eligible)
    return {
        "schema": "aloha_donor_action_window_followup_v1",
        "status": "pilot_complete" if phase == "pilot" else (
            "complete" if complete_run else "partial_followup_complete"),
        "phase": phase,
        "training_performed": False,
        "new_benchmark_rollout": False,
        "policy_inference_performed": bool(query_meta),
        "candidate_comparisons": len(rows),
        "eligible_comparisons": len(eligible),
        "completed_case_count": len(completed),
        "completed_native_branch_count": len(native),
        "completed_native_disagreement_case_count": sum(
            1 for row in completed if (case_output_dir(row) / "native_summary.json").is_file()
            and json.loads((case_output_dir(row) / "native_summary.json").read_text(encoding="utf-8")).get(
                "native_disagreement")),
        "discovery_followup_windows": ["actions_1_4", "actions_5_8"],
        "selection_sha256": selection_sha,
        "discovery_decision_sha256": discovery_sha,
        "runner_sha256": sha_file(Path(__file__)),
        "source_trace_integrity": "SHA-256 checked before reconstruction and again before branch replay",
        "source_native_query_parity": "The original winning head must reproduce the saved first eight actions within the locked tolerance before any branch is run.",
        "summary_outputs": {
            name: {"sha256": sha_file(OUT / name), "size_bytes": (OUT / name).stat().st_size}
            for name in ("native_summary.csv", "swap_summary.csv", "branch_summary.csv", "per_action.csv")
            if (OUT / name).is_file()
        },
        "query_runtime": query_meta,
    }


def main() -> None:
    global OUT, SELECTION
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("preflight", "pilot", "full"), required=True)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    SELECTION = args.selection if args.selection.is_absolute() else ROOT / args.selection
    OUT = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    rows, selector_manifest, discovery, selection_sha, discovery_sha = validate_inputs()
    eligible = eligible_rows(rows)
    pilot = pilot_rows(rows)
    if len(pilot) != int(selector_manifest.get("pilot_comparisons", -1)):
        raise ValueError(f"Pilot selection has {len(pilot)} rows, but selector manifest declares "
                         f"{selector_manifest.get('pilot_comparisons')}")
    frozen_pilot = {row["case_id"] for row in rows if row.get("pilot_selected", "").lower() == "true"}
    if frozen_pilot != {row["case_id"] for row in pilot}:
        raise ValueError("Recomputed pilot cases differ from the frozen selector pilot flags")
    if args.phase == "preflight":
        print(json.dumps({"status": "preflight_passed", "candidate_count": len(rows),
                          "eligible_count": len(eligible), "pilot_count": len(pilot),
                          "selection_sha256": selection_sha,
                          "discovery_windows": discovery["followup_windows"]}, indent=2))
        return
    rows_to_run = pilot if args.phase == "pilot" else eligible
    OUT.mkdir(parents=True, exist_ok=True)
    # The selection and discovery hashes define the resumable run. Refuse to
    # merge artifacts produced against a changed candidate list or window lock.
    protocol_path = OUT / "followup_lock.json"
    protocol = {"schema": "aloha_donor_action_window_followup_lock_v1",
                "selection_sha256": selection_sha, "discovery_decision_sha256": discovery_sha,
                "selection_manifest_sha256": sha_file(SELECTION_MANIFEST),
                "discovery_inputs": discovery.get("outputs", {}),
                "runner_sha256": sha_file(Path(__file__)),
                "eligible_case_keys": [case_key(row) for row in eligible],
                "pilot_case_keys": [case_key(row) for row in pilot],
                "windows": discovery["followup_windows"]}
    if protocol_path.is_file():
        previous_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if previous_protocol != protocol:
            previous_inputs = {key: value for key, value in previous_protocol.items()
                               if key != "runner_sha256"}
            current_inputs = {key: value for key, value in protocol.items() if key != "runner_sha256"}
            has_branch_outputs = any(
                path.name in {"native_summary.json", "branch_summary.csv", "per_action.csv"}
                for path in (OUT / "cases").glob("**/*") if path.is_file()
            ) if (OUT / "cases").is_dir() else False
            if previous_inputs != current_inputs or has_branch_outputs:
                raise ValueError("Existing follow-up output is locked to different inputs, or already has "
                                 "branch artifacts for earlier runner bytes")
            # Before branch execution, native command queries are rerun and
            # overwritten. Permit a code-lock refresh only for identical frozen
            # inputs and while no branch outcomes have been materialized.
            write_json(protocol_path, protocol)
    else:
        write_json(protocol_path, protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] {len(rows_to_run)} selected cases for {args.phase}", flush=True)
    prepared = prepare_case_inputs(rows_to_run, selection_sha)
    if len(prepared) != len(rows_to_run):
        raise RuntimeError(f"Prepared {len(prepared)} inputs for {len(rows_to_run)} selected cases")
    # Delay importing Torch and the model stack until source fork reconstruction
    # has passed for the entire pilot/full batch.
    model_runtime = load_model_runtime()
    import query_aloha_native_dispatches as native_query
    query_meta = query_heads(prepared, selection_sha, native_query)
    summaries, steps = run_simulation(prepared, selection_sha)
    manifest = build_run_manifest(rows, selection_sha, discovery_sha, args.phase, query_meta)
    manifest["runtime"] = {"python": sys.version, "torch": str(model_runtime[0].__version__),
                           "cuda_device": model_runtime[0].cuda.get_device_name(0),
                           "cuda_runtime": model_runtime[0].version.cuda}
    manifest["selected_case_count_this_phase"] = len(prepared)
    manifest["new_branch_summary_rows_this_phase"] = len(summaries)
    manifest["new_per_action_rows_this_phase"] = len(steps)
    name = "pilot_manifest.json" if args.phase == "pilot" else "run_manifest.json"
    write_json(OUT / name, manifest)
    write_json(OUT / "progress.json", {"status": manifest["status"], "phase": args.phase,
                                      "completed_case_count": manifest["completed_case_count"],
                                      "eligible_case_count": len(eligible),
                                      "updated_unix_time": time.time()})
    print(json.dumps({"status": manifest["status"], "phase": args.phase,
                      "completed_cases": manifest["completed_case_count"],
                      "eligible_cases": len(eligible), "native_branches": manifest[
                          "completed_native_branch_count"],
                      "swap_summary_rows": sum(r["branch_factor"] != "native" for r in summaries),
                      "output": OUT.as_posix()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
