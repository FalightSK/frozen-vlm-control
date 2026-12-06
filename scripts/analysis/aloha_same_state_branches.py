"""Run audited, same-state ALOHA native-prefix branches with restore sham controls.

Branch execution is refused unless an independent approval JSON matches the
exact frozen selection-lock file SHA. See tmp/docs/aloha_same_state_branch_protocol_v1.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import gym_aloha  # noqa: F401
import mujoco
import numpy as np
from configs.registry import get_config
from data.aloha import resize_frame
from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256

BACKBONES = {"GR00T": "groot", "Qwen": "qwen3vl"}
CODE_SOURCE_RELATIVE_PATHS = (
    "scripts/analysis/capture_aloha_same_state_inputs.py",
    "scripts/analysis/query_aloha_native_dispatches.py",
    "scripts/analysis/query_aloha_native_dispatches_overlay.py",
    "scripts/analysis/aloha_same_state_branches.py",
    "scripts/analysis/probe_aloha_matched_action_overlay.py",
    "scripts/evaluate.py",
    "asset/tmp_analysis/flow_head_inspection_v1/run_flow_head_inspection.py",
    "asset/tmp_analysis/stage4_action_head_probe_v1/run_action_head_probe.py",
    "models/vla.py", "models/vla_train.py", "models/flow_matching.py",
    "models/backbones.py", "models/vision_patch_projection.py",
    "experiment_protocol.py", "configs/registry.py", "configs/base_config.py",
    "configs/aloha/exp01_baseline.py", "configs/aloha/exp05_groot_transfer.py",
    "configs/aloha/exp06_qwen3vl_transfer.py", "envs/aloha_env.py",
    "data/aloha/__init__.py", "data/aloha/dataset.py", "data/libero/dataset.py",
    "data/libero/frames.py", "data/hdf5_embeddings.py", "scripts/precompute.py",
)


def code_source_paths() -> dict[str, Path]:
    return {relative: ROOT / relative for relative in CODE_SOURCE_RELATIVE_PATHS}


def build_model_asset_provenance() -> dict:
    protocol_relative = "docs/analysis/aloha_matched_action_probe/protocol_lock.json"
    protocol_path = ROOT / protocol_relative
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    source_root = protocol["transformers_overlay"]["source_root"].rstrip("/")
    external_prefix = f"external:{source_root}/"
    overlay_prefixes = (external_prefix + "transformers/", external_prefix + "huggingface_hub/")
    inputs = protocol["inputs_sha256"]
    assets = {path: digest for path, digest in inputs.items() if path.startswith("asset/models/")}
    overlay = {path.removeprefix("external:"): digest for path, digest in inputs.items()
               if path.startswith(overlay_prefixes)}
    if not assets or not overlay:
        raise ValueError("existing ALOHA protocol lock lacks model/processor assets or Transformers overlay sources")
    provenance = {
        "source_protocol_lock": {"path": protocol_relative, "sha256": sha_file(protocol_path)},
        "model_asset_sha256": assets,
        "transformers_overlay": protocol["transformers_overlay"],
        "overlay_source_sha256": overlay,
        "verification_rule": "rehash every listed model/processor and overlay source file before any model query",
    }
    verify_model_asset_provenance({"model_asset_provenance": provenance})
    return provenance


def verify_model_asset_provenance(lock: dict) -> dict:
    provenance = lock.get("model_asset_provenance", lock)
    source = provenance.get("source_protocol_lock", {})
    protocol_path = resolve(source.get("path", ""))
    if not protocol_path.is_file() or sha_file(protocol_path) != source.get("sha256"):
        raise ValueError("backbone/processor asset protocol lock differs from captured provenance")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    overlay_cfg = protocol.get("transformers_overlay", {})
    if provenance.get("transformers_overlay") != overlay_cfg:
        raise ValueError("Transformers compatibility overlay config differs from source protocol lock")
    source_root = overlay_cfg.get("source_root", "").rstrip("/")
    external_prefix = f"external:{source_root}/"
    overlay_prefixes = (external_prefix + "transformers/", external_prefix + "huggingface_hub/")
    inputs = protocol["inputs_sha256"]
    expected_assets = {path: digest for path, digest in inputs.items() if path.startswith("asset/models/")}
    expected_overlay = {path.removeprefix("external:"): digest for path, digest in inputs.items()
                        if path.startswith(overlay_prefixes)}
    if provenance.get("model_asset_sha256") != expected_assets:
        raise ValueError("runnable lock model/processor asset pins differ from existing verified lock")
    if provenance.get("overlay_source_sha256") != expected_overlay:
        raise ValueError("runnable lock overlay source pins differ from existing verified lock")
    verified = {"model_assets": 0, "overlay_sources": 0}
    for relative, expected in expected_assets.items():
        path = resolve(relative)
        if not path.is_file() or sha_file(path) != expected:
            raise ValueError(f"locked backbone/processor asset changed: {relative}")
        verified["model_assets"] += 1
    for absolute, expected in expected_overlay.items():
        path = Path(absolute)
        if not path.is_file() or sha_file(path) != expected:
            raise ValueError(f"locked Transformers overlay source changed: {absolute}")
        verified["overlay_sources"] += 1
    return verified


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(value) -> str:
    a = np.ascontiguousarray(np.asarray(value))
    head = json.dumps((a.shape, a.dtype.str), separators=(",", ":")).encode()
    return sha_bytes(head + a.tobytes())


def non_backbone_config_signature(cfg) -> dict:
    values = dict(vars(cfg))
    ignored = {"vlm_backbone", "repo_id", "model_path", "output_dir", "dataset_path",
               "dataset_root", "embeddings_cache", "device", "task_text", "state_mean",
               "state_std", "action_mean", "action_std"}
    values = {k: v for k, v in values.items() if k not in ignored}
    return json.loads(json.dumps(values, sort_keys=True, ensure_ascii=False,
                                 allow_nan=False, default=str))


def config_signature_sha(signature: dict) -> str:
    return sha_bytes(json.dumps(signature, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False).encode("utf-8"))


def task_text_sha(cfg) -> str:
    return sha_bytes(str(cfg.task_text).encode("utf-8"))


def assert_shared_x0(expected_sha: str, observed_sha: str, label: str,
                     expected_array=None, observed_array=None) -> None:
    if expected_sha != observed_sha:
        raise ValueError(f"paired native heads did not share explicit x0 bytes: {label}")
    if expected_array is not None and observed_array is not None:
        if not np.array_equal(np.asarray(expected_array), np.asarray(observed_array)):
            raise ValueError(f"paired native heads have different explicit x0 arrays: {label}")


def assert_normalization_stats(cfg, lock: dict, stats_key: str) -> tuple[str, str]:
    state = array_sha(np.asarray([cfg.state_mean, cfg.state_std], dtype=np.float64))
    action = array_sha(np.asarray([cfg.action_mean, cfg.action_std], dtype=np.float64))
    expected_state = lock.get("state_normalization_sha256_by_model_seed", {}).get(stats_key)
    expected_action = lock.get("action_denormalization_sha256_by_model_seed", {}).get(stats_key)
    if not expected_state or not expected_action or state != expected_state or action != expected_action:
        raise ValueError(f"checkpoint normalization/denormalization stats differ from frozen lock: {stats_key}")
    return state, action


def resolve(path_text: str) -> Path:
    p = Path(path_text)
    return p if p.is_absolute() else ROOT / p


def require_file(spec: dict, label: str) -> Path:
    path = resolve(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    expected = spec.get("sha256")
    actual = sha_file(path)
    if expected and actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")
    return path


def lock_cases(lock: dict) -> tuple[list[dict], int, int]:
    if lock.get("schema") != "aloha_same_state_branch_v1" or lock.get("status") != "ready_for_independent_review":
        raise ValueError("runner requires a CPU-captured derived lock ready for independent review")
    source_lock = lock.get("source_selection_lock", {})
    if not source_lock.get("path") or not source_lock.get("sha256") or not lock.get("input_archive"):
        raise ValueError("runnable lock must pin its source selector and captured query-input archive")
    if (not lock.get("model_asset_provenance") or not lock.get("common_fixed_task_text_sha256")
            or not lock.get("common_non_backbone_config_signature_sha256")):
        raise ValueError("runnable lock lacks the VLM asset, instruction, or head-config pins")
    if set(lock.get("code_sha256", {})) != set(code_source_paths()):
        raise ValueError("runnable lock must pin the complete native-query source set")
    if (not lock.get("model_asset_provenance") or not lock.get("common_fixed_task_text_sha256")
            or not lock.get("common_non_backbone_config_signature_sha256")):
        raise ValueError("runnable lock lacks the VLM asset, instruction, or head-config pins")
    if set(lock.get("code_sha256", {})) != set(code_source_paths()):
        raise ValueError("runnable lock must pin the complete native-query source set")
    cases = lock.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("selection lock has no cases")
    prefix = int(lock.get("prefix_action_count", 8))
    measure = lock.get("dispatch_and_proximal_measures", {})
    continuation = int(lock.get("common_continuation_action_count",
                                 measure.get("common_archived_continuation_actions", 16)))
    if prefix != 8 or continuation != 16:
        raise ValueError("protocol is locked to 8 dispatched + 16 common continuation actions")
    endpoint = lock.get("primary_endpoint", {})
    if (endpoint.get("name") != "s10_by_24"
            or int(endpoint.get("branch_horizon_actions", -1)) != 24
            or int(endpoint.get("consecutive_table_free_finger_contact_steps", -1)) != 10
            or endpoint.get("exact_predicate") != "right_donor_task_finger_box_contact AND NOT box_table_contact"
            or float(measure.get("geometric_lift_bottom_clearance_threshold_m", -1)) != 0.02
            or int(measure.get("proximal_height_gain_window_actions", -1)) != 8):
        raise ValueError("primary endpoint must be frozen as exact S10 within 24 actions")
    common_draw_ids = None
    case_ids = []
    for case in cases:
        for key in ("case_id", "split", "phase", "pair_outcome", "training_seed", "initial_state_id", "source_policy",
                    "source_replan_index", "fork_action_index_zero_based", "fork_before_action_1based", "source_trace_path",
                    "source_trace_sha256", "source_policy_sampling_seed", "source_environment_seed",
                    "reset_state_sha256", "reset_image_sha256", "fork_resized_image_sha256",
                    "fork_agent_state_sha256", "fork_integration_state_sha256", "fork_simulator_state_sha256",
                    "input_image_key", "input_state_key", "input_image_sha256", "input_state_sha256"):
            if key not in case:
                raise ValueError(f"case missing required field {key}: {case.get('case_id')}")
            if case[key] in (None, ""):
                raise ValueError(f"case has an uncaptured required field {key}: {case.get('case_id')}")
        case_ids.append(case["case_id"])
        case["environment_seed"] = int(case["source_environment_seed"])
        case["policy_sampling_seed"] = int(case["source_policy_sampling_seed"])
        case["source_reset_state_sha256"] = case["reset_state_sha256"]
        case["source_reset_raw_image_sha256"] = case["reset_image_sha256"]
        case["source_result_json_path"] = case.get("source_result_path")
        case["source_result_json_sha256"] = case.get("source_result_sha256")
        if case.get("previously_inspected_case") and case["split"] != "discovery":
            raise ValueError(f"previously inspected start is in the selected cohort: {case['case_id']}")
        if case["source_policy"] not in BACKBONES:
            raise ValueError(f"invalid source_policy in {case['case_id']}")
        if int(case["fork_action_index_zero_based"]) % 8:
            raise ValueError(f"fork is not at an 8-action query boundary: {case['case_id']}")
        draws = case.get("noise_draws", lock.get("noise_draws", []))
        ids = [str(d["draw_id"]) for d in draws]
        if len(ids) != 2 or len(set(ids)) != 2 or "source" not in ids:
            raise ValueError(f"each case needs exactly source + one repeated-noise draw: {case['case_id']}")
        if common_draw_ids is None:
            common_draw_ids = set(ids)
        elif common_draw_ids != set(ids):
            raise ValueError("all paired cases must use the same two noise draw IDs")
        case["_noise_draws"] = draws
        if int(case["fork_action_index_zero_based"]) != int(case["source_replan_index"]) * 8:
            raise ValueError(f"fork index and source query phase disagree: {case['case_id']}")
        if int(case["fork_before_action_1based"]) != int(case["fork_action_index_zero_based"]) + 1:
            raise ValueError(f"fork one-based/zero-based action indices disagree: {case['case_id']}")
    # Reset identities cannot cross splits, even through an alias from another head/seed.
    split_by_reset = {}
    id_to_reset = {}
    for case in cases:
        reset_hash = case["source_reset_state_sha256"]
        sid = int(case["initial_state_id"])
        if sid in id_to_reset and id_to_reset[sid] != reset_hash:
            raise ValueError(f"initial_state_id aliases differing reset hashes: {sid}")
        id_to_reset[sid] = reset_hash
        previous = split_by_reset.setdefault(reset_hash, case["split"])
        if previous != case["split"]:
            raise ValueError(f"reset-state hash crosses discovery/verification: {sid}")
    excluded = {int(v) for v in lock.get("excluded_initial_state_ids", [])}
    reused = sorted(excluded.intersection(id_to_reset))
    if reused:
        raise ValueError(f"previously inspected starts appear in branch cohort: {reused}")
    expected_case_ids = lock.get("selection_lock_membership_case_ids", [])
    if len(case_ids) != len(set(case_ids)) or case_ids != expected_case_ids:
        raise ValueError("derived runnable case membership differs from the frozen selector membership")
    missing_strata = lock.get("missing_strata", lock.get("missing_cells"))
    if not isinstance(missing_strata, list):
        raise ValueError("selection lock must explicitly record missing strata/cells")
    expected_ids = lock.get("unique_reset_ids_by_split", {})
    for split in expected_ids:
        actual = {int(c["initial_state_id"]) for c in cases if c["split"] == split}
        if actual != {int(v) for v in expected_ids[split]}:
            raise ValueError(f"selected reset IDs differ from frozen split list: {split}")
    caps = lock.get("split_unique_reset_caps", {})
    for split in {c["split"] for c in cases}:
        n = len({c["source_reset_state_sha256"] for c in cases if c["split"] == split})
        if split in caps and n > int(caps[split]):
            raise ValueError(f"{split} reset count {n} exceeds locked cap {caps[split]}")
    return cases, prefix, continuation


def require_approval(lock_path: Path, approval_path: Path) -> dict:
    if not approval_path.is_file():
        raise PermissionError(f"independent lock approval is required: {approval_path}")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if (approval.get("status") != "approved_for_query_and_branch"
            or approval.get("selection_lock_sha256") != sha_file(lock_path)):
        raise PermissionError("approval does not approve the exact selection-lock bytes")
    return approval


def verify_code_pins(lock: dict) -> None:
    paths = code_source_paths()
    pins = lock.get("code_sha256", {})
    if set(pins) != set(paths):
        raise ValueError("runnable-lock code pins do not cover the complete native-query source set")
    for name, path in paths.items():
        actual = sha_file(path)
        if not pins.get(name) or actual != pins[name]:
            raise ValueError(f"{name} source differs from runnable-lock pin: expected={pins.get(name)}, actual={actual}")


def integration_state(model, data) -> np.ndarray:
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    m, d = getattr(model, "ptr", model), getattr(data, "ptr", data)
    state = np.empty(mujoco.mj_stateSize(m, spec), np.float64)
    mujoco.mj_getState(m, d, state, spec)
    return state


def restore(model, data, state: np.ndarray) -> None:
    m, d = getattr(model, "ptr", model), getattr(data, "ptr", data)
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_setState(m, d, state, spec)
    mujoco.mj_forward(m, d)


def has_contact(model, data, a_name: str, b_name: str) -> bool:
    a, b = model.geom(a_name).id, model.geom(b_name).id
    return any({int(c.geom1), int(c.geom2)} == {a, b} for c in data.contact[:data.ncon])


def clearance(model, data, box_id: int, table_id: int) -> tuple[float, float]:
    mesh_id = int(model.geom_dataid[table_id])
    start, count = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    verts = model.mesh_vert[start:start + count]
    verts = verts @ data.geom_xmat[table_id].reshape(3, 3).T + data.geom_xpos[table_id]
    table_top = float(verts[:, 2].max())
    half = model.geom_size[box_id]
    corners = np.asarray([[sx * half[0], sy * half[1], sz * half[2]]
                          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    corners = corners @ data.geom_xmat[box_id].reshape(3, 3).T + data.geom_xpos[box_id]
    return float(corners[:, 2].min() - table_top), table_top


def replay_source_to_fork(env, case: dict, expected_image_sha: str, expected_state_sha: str):
    trace_path = resolve(case["source_trace_path"])
    if not trace_path.is_file() or sha_file(trace_path) != case["source_trace_sha256"]:
        raise ValueError(f"source trace hash mismatch: {case['case_id']}")
    with np.load(trace_path, allow_pickle=False) as z:
        ids = z["initial_state_ids"].tolist()
        if ids.count(int(case["initial_state_id"])) != 1:
            raise ValueError(f"source trace start ID is not unique: {case['case_id']}")
        i = ids.index(int(case["initial_state_id"]))
        trace = {k: z[f"ep{i:04d}_{k}"].copy() for k in ("state", "next_state", "action", "reward")}
    fork = int(case["fork_action_index_zero_based"])
    if fork + 24 > len(trace["action"]):
        raise ValueError(f"fork has insufficient 24-action source continuation: {case['case_id']}")
    obs, _ = env.reset(seed=int(case["environment_seed"]))
    model, data = env.unwrapped._env.physics.model, env.unwrapped._env.physics.data
    if _mujoco_state_sha256(data) != case["source_reset_state_sha256"]:
        raise RuntimeError(f"reset MuJoCo hash mismatch: {case['case_id']}")
    if _observation_image_sha256(obs["pixels"]["top"]) != case["source_reset_raw_image_sha256"]:
        raise RuntimeError(f"reset image hash mismatch: {case['case_id']}")
    free_streak = 0
    first_s10_confirmation = None
    for t in range(fork):
        if not np.allclose(np.asarray(obs["agent_pos"], np.float32), trace["state"][t], atol=1e-6, rtol=0):
            raise RuntimeError(f"source pre-action replay mismatch {case['case_id']} step {t + 1}")
        obs, reward, term, trunc, _ = env.step(np.asarray(trace["action"][t], np.float32))
        if int(reward) != int(trace["reward"][t]) or not np.allclose(
                np.asarray(obs["agent_pos"], np.float32), trace["next_state"][t], atol=1e-6, rtol=0):
            raise RuntimeError(f"source post-action replay mismatch {case['case_id']} step {t + 1}")
        right, _left, table = contact_row(model, data)
        free_streak = free_streak + 1 if right and not table else 0
        if free_streak == 10 and first_s10_confirmation is None:
            first_s10_confirmation = t + 1
        if term or trunc:
            raise RuntimeError(f"source episode ended before fork: {case['case_id']}")
    image = np.asarray(resize_frame(np.asarray(obs["pixels"]["top"]), 320, 240), dtype=np.uint8)
    state = np.asarray(obs["agent_pos"], dtype=np.float32)
    if case.get("fork_resized_image_sha256") and array_sha(image) != case["fork_resized_image_sha256"]:
        raise RuntimeError(f"fork image hash mismatch: {case['case_id']}")
    if case.get("fork_agent_state_sha256") and array_sha(state) != case["fork_agent_state_sha256"]:
        raise RuntimeError(f"fork agent-state hash mismatch: {case['case_id']}")
    if ((expected_image_sha is not None and array_sha(image) != expected_image_sha)
            or (expected_state_sha is not None and array_sha(state) != expected_state_sha)):
        raise RuntimeError(f"query inputs differ from independent branch replay: {case['case_id']}")
    if (case.get("pre_fork_residual_table_free_donor_contact_streak") is not None
            and int(case["pre_fork_residual_table_free_donor_contact_streak"]) != free_streak):
        raise RuntimeError(f"pre-fork S10 residual streak differs from CPU capture: {case['case_id']}")
    fork_state = integration_state(model, data)
    fork_integration_hash = array_sha(fork_state)
    fork_simulator_hash = _mujoco_state_sha256(data)
    if fork_integration_hash != case["fork_integration_state_sha256"]:
        raise RuntimeError(f"full MuJoCo integration-state hash differs from CPU capture: {case['case_id']}")
    if fork_simulator_hash != case["fork_simulator_state_sha256"]:
        raise RuntimeError(f"full MuJoCo simulator-state hash differs from CPU capture: {case['case_id']}")
    case["_replayed_pre_fork_residual_s10"] = int(free_streak)
    case["_replayed_source_s10_confirmation"] = first_s10_confirmation
    declared_confirmation = case.get("source_S10_confirmation_action")
    if declared_confirmation in (None, ""):
        declared_confirmation = None
    else:
        declared_confirmation = int(declared_confirmation)
    if declared_confirmation != first_s10_confirmation and first_s10_confirmation is not None:
        raise RuntimeError(f"pre-fork S10 confirmation differs from frozen source event: {case['case_id']}")
    if declared_confirmation is not None and declared_confirmation <= fork:
        raise RuntimeError(f"selected branch fork is after source S10 confirmation: {case['case_id']}")
    return trace, fork_state, obs


def contact_row(model, data) -> tuple[bool, bool, bool]:
    return (has_contact(model, data, "red_box", "vx300s_right/10_right_gripper_finger"),
            has_contact(model, data, "red_box", "vx300s_left/10_left_gripper_finger"),
            has_contact(model, data, "red_box", "table"))


def run_actions(env, case, trace, fork_state, actions, prefix_count, model_tag, draw_id, clearance_threshold=0.02):
    model, data = env.unwrapped._env.physics.model, env.unwrapped._env.physics.data
    restore(model, data, fork_state)
    env._elapsed_steps = int(case["fork_action_index_zero_based"])
    if array_sha(integration_state(model, data)) != array_sha(fork_state):
        raise RuntimeError("restored case fork integration state differs")
    box_id, table_id = model.geom("red_box").id, model.geom("table").id
    finger_ids = [g for g in range(model.ngeom) if "vx300s_right" in (model.geom(g).name or "")
                  and "finger" in (model.geom(g).name or "")]
    if not finger_ids:
        raise RuntimeError("right finger geometry missing")
    fork_cube = data.geom_xpos[box_id].astype(np.float64).copy()
    fork_fingers = data.geom_xpos[finger_ids].astype(np.float64).mean(axis=0)
    rows = []
    terminated = False
    for i, action in enumerate(actions):
        raw_obs = env.unwrapped._env.task.get_observation(env.unwrapped._env.physics)
        pre_state = np.asarray(raw_obs["qpos"], np.float32)
        obs, reward, term, trunc, _ = env.step(np.asarray(action, np.float32))
        right, left, table = contact_row(model, data)
        clear, table_top = clearance(model, data, box_id, table_id)
        cube = data.geom_xpos[box_id].astype(np.float64).copy()
        finger = data.geom_xpos[finger_ids].astype(np.float64).mean(axis=0)
        post_state = np.asarray(obs["agent_pos"], np.float32)
        height_gain = float(cube[2] - fork_cube[2])
        rows.append({
            "case_id": case["case_id"], "split": case["split"], "training_seed": int(case["training_seed"]),
            "initial_state_id": int(case["initial_state_id"]), "source_policy": case["source_policy"],
            "selection_phase": case["phase"], "selection_cell": case.get("selection_cell"),
            "pair_outcome": case["pair_outcome"], "event_step": case.get("event_step"),
            "branch_backbone": model_tag, "noise_draw_id": draw_id, "branch_step_1based": i + 1,
            "source_step_1based": int(case["fork_action_index_zero_based"]) + i + 1,
            "phase": "dispatched_prefix" if i < prefix_count else "common_archived_continuation",
            "action_dim13_target": float(action[13]), "pre_state_dim13": float(pre_state[13]),
            "closure_lead_dim13": float(pre_state[13] - action[13]), "reward": int(reward),
            "right_donor_finger_cube_contact": bool(right), "left_receiver_finger_cube_contact": bool(left),
            "cube_table_contact": bool(table), "table_free_donor_contact": bool(right and not table),
            "exact_R2_donor_contact_off_table": bool(right and not table),
            "exact_R4_receiver_contact_off_table": bool(left and not table),
            "reward_code_ge_2": bool(int(reward) >= 2), "reward_code_ge_4": bool(int(reward) >= 4),
            "cube_xyz_m": cube.tolist(), "cube_height_gain_from_fork_m": height_gain,
            "cube_bottom_clearance_m": clear, "table_top_z_m": table_top,
            "cube_minus_donor_finger_xyz_m": (cube - finger).tolist(),
            "relative_cube_donor_motion_from_fork_m": float(np.linalg.norm((cube - finger) - (fork_cube - fork_fingers))),
            "geometric_lift_bottom_clearance_threshold_m": float(clearance_threshold),
            "geometric_lift": bool(right and not table and clear >= clearance_threshold),
            "post_agent_state": post_state.tolist(),
            "post_agent_state_sha256": array_sha(post_state),
            "integration_state_sha256": array_sha(integration_state(model, data)),
            "terminated": bool(term), "truncated": bool(trunc),
        })
        if term or trunc:
            terminated = True
            break
    return rows, terminated


def assert_sham(rows, sham_rows):
    if len(rows) != len(sham_rows):
        raise RuntimeError("restored sham action count differs")
    for original, sham in zip(rows, sham_rows):
        for key in ("integration_state_sha256", "post_agent_state_sha256", "reward", "cube_xyz_m",
                    "right_donor_finger_cube_contact", "left_receiver_finger_cube_contact", "cube_table_contact",
                    "table_free_donor_contact", "cube_height_gain_from_fork_m", "cube_bottom_clearance_m"):
            if original[key] != sham[key]:
                raise RuntimeError(f"snapshot/sham mismatch at step {original['branch_step_1based']} field {key}")


def _s10_summary(rows: list[dict], residual_before_fork: int, fork_index0: int, carry: bool,
                 prior_confirmation_source: int | None = None) -> dict:
    free = [r["exact_R2_donor_contact_off_table"] for r in rows]
    streak = int(residual_before_fork) if carry else 0
    if carry and prior_confirmation_source is not None:
        confirmation_source = int(prior_confirmation_source)
        start_source = confirmation_source - 9
        confirmation_branch = None
        start_branch = None
    elif carry and streak >= 10:
        confirmation_source = int(fork_index0)
        start_source = confirmation_source - 9
        confirmation_branch = None
        start_branch = None
    else:
        confirmation_source = start_source = confirmation_branch = start_branch = None
        for i, hit in enumerate(free):
            streak = streak + 1 if hit else 0
            if streak >= 10:
                confirmation_source = int(fork_index0) + i + 1
                start_source = confirmation_source - 9
                confirmation_branch = i + 1
                start_branch = start_source - int(fork_index0)
                break
    start_offset = None if start_source is None else int(start_source) - int(fork_index0)
    return {"s10_attained": confirmation_source is not None,
            "s10_confirmation_branch_step_1based": confirmation_branch,
            "s10_start_branch_step_1based": start_branch if start_offset is not None and start_offset > 0 else None,
            "s10_start_offset_from_fork_actions": start_offset,
            "s10_start_source_step_1based": start_source,
            "s10_confirmation_source_step_1based": confirmation_source,
            "s10_onset_predates_or_is_at_fork": bool(start_source is not None and start_source <= fork_index0)}


def endpoint_status(s10: dict, steps_executed: int, horizon: int = 24) -> tuple[bool | None, str]:
    if s10["s10_attained"]:
        return True, "attained"
    if int(steps_executed) < int(horizon):
        return None, "censored_before_24"
    return False, "not_attained_in_24_actions"


def summarize(rows: list[dict], residual_before_fork: int, fork_index0: int,
              prior_confirmation_source: int | None = None, horizon: int = 24) -> dict:
    primary_s10 = _s10_summary(rows, residual_before_fork, fork_index0, carry=True,
                               prior_confirmation_source=prior_confirmation_source)
    new_s10 = _s10_summary(rows, 0, fork_index0, carry=False)
    primary_by_horizon, primary_status = endpoint_status(primary_s10, len(rows), horizon)
    new_by_horizon, new_status = endpoint_status(new_s10, len(rows), horizon)
    prefix = rows[:8]
    first8_complete = len(prefix) == 8
    return {
        "steps_executed": len(rows),
        "first_donor_contact_step_1based": next((r["branch_step_1based"] for r in rows if r["right_donor_finger_cube_contact"]), None),
        "first_geometric_lift_step_1based": next((r["branch_step_1based"] for r in rows if r["geometric_lift"]), None),
        "pre_fork_residual_table_free_donor_contact_streak": int(residual_before_fork),
        "primary_s10_by_24": primary_by_horizon,
        "primary_s10_status": primary_status,
        "primary_s10_start_source_step_1based": primary_s10["s10_start_source_step_1based"],
        "primary_s10_confirmation_source_step_1based": primary_s10["s10_confirmation_source_step_1based"],
        "primary_s10_confirmation_branch_step_1based": primary_s10["s10_confirmation_branch_step_1based"],
        "primary_s10_start_offset_from_fork_actions": primary_s10["s10_start_offset_from_fork_actions"],
        "primary_s10_onset_predates_or_is_at_fork": primary_s10["s10_onset_predates_or_is_at_fork"],
        "new_postfork_only_s10_by_24": new_by_horizon,
        "new_postfork_only_s10_status": new_status,
        "new_postfork_only_s10_start_branch_step_1based": new_s10["s10_start_branch_step_1based"],
        "new_postfork_only_s10_start_offset_from_fork_actions": new_s10["s10_start_offset_from_fork_actions"],
        "new_postfork_only_s10_confirmation_source_step_1based": new_s10["s10_confirmation_source_step_1based"],
        "first8_actions_observed": len(prefix),
        "first8_complete": first8_complete,
        "first8_table_free_donor_contact_steps": sum(r["table_free_donor_contact"] for r in prefix),
        "first8_end_cube_center_height_gain_m": prefix[-1]["cube_height_gain_from_fork_m"] if first8_complete else None,
        "first8_max_upward_cube_center_excursion_m": max((r["cube_height_gain_from_fork_m"] for r in prefix), default=0.0) if first8_complete else None,
        "first8_max_cube_donor_relative_motion_m": max((r["relative_cube_donor_motion_from_fork_m"] for r in prefix), default=0.0) if first8_complete else None,
        "max_cube_height_gain_observed_m": max((r["cube_height_gain_from_fork_m"] for r in rows), default=None),
        "max_cube_bottom_clearance_observed_m": max((r["cube_bottom_clearance_m"] for r in rows), default=None),
        "first_exact_R2_step_1based": next((r["branch_step_1based"] for r in rows if r["exact_R2_donor_contact_off_table"]), None),
        "first_exact_R4_step_1based": next((r["branch_step_1based"] for r in rows if r["exact_R4_receiver_contact_off_table"]), None),
        "reward_code_ge_4_seen": any(r["reward_code_ge_4"] for r in rows),
    }


def endpoint_denominators(records: list[dict], status_field: str) -> dict:
    def count(rows):
        n_attained = sum(r[status_field] == "attained" for r in rows)
        n_not_attained = sum(r[status_field] == "not_attained_in_24_actions" for r in rows)
        n_censored = sum(r[status_field] == "censored_before_24" for r in rows)
        return {"total_n": len(rows), "attained_n": n_attained,
                "not_attained_in_24_actions_n": n_not_attained, "censored_before_24_n": n_censored,
                "eligible_n": n_attained + n_not_attained}
    keys = ("split", "training_seed", "branch_backbone", "noise_draw_id")
    grouped = {}
    for record in records:
        key = tuple(record[k] for k in keys)
        grouped.setdefault(key, []).append(record)
    return {"overall": count(records), "by_split_seed_backbone_draw": [
        {**dict(zip(keys, key)), **count(rows)} for key, rows in sorted(grouped.items())]}


def load_dispatch(dispatch_manifest_path: Path):
    meta = json.loads(dispatch_manifest_path.read_text(encoding="utf-8"))
    archive_path = require_file(meta["dispatch_archive"], "dispatch archive")
    if not meta.get("status", "").endswith("complete"):
        raise ValueError("dispatch manifest is not complete")
    with np.load(archive_path, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    rows = {(r["case_id"], r["backbone"], r["draw_id"]): r for r in meta["queries"]}
    return meta, arrays, rows


def run(lock_path: Path, dispatch_manifest_path: Path, output: Path, approval_path: Path):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    cases, prefix_count, continuation_count = lock_cases(lock)
    verify_code_pins(lock)
    approval = require_approval(lock_path, approval_path)
    dispatch_meta, dispatch_arrays, dispatch_rows = load_dispatch(dispatch_manifest_path)
    if dispatch_meta["selection_lock_sha256"] != sha_file(lock_path):
        raise ValueError("dispatch selection-lock SHA differs")
    config_preflight = dispatch_meta.get("config_preflight", {})
    if (config_preflight.get("status") != "passed_before_model_query"
            or config_preflight.get("task_text_sha256") != lock.get("common_fixed_task_text_sha256")
            or config_preflight.get("non_backbone_config_signature_sha256")
            != lock.get("common_non_backbone_config_signature_sha256")):
        raise ValueError("dispatch manifest lacks the required all-checkpoint config preflight")
    model_assets = dispatch_meta.get("model_asset_provenance_verified", {})
    expected_assets = lock.get("model_asset_provenance", {})
    if (model_assets.get("model_assets") != len(expected_assets.get("model_asset_sha256", {}))
            or model_assets.get("overlay_sources") != len(expected_assets.get("overlay_source_sha256", {}))):
        raise ValueError("dispatch manifest does not confirm all pinned backbone/overlay files were verified")
    overlay_runtime = dispatch_meta.get("transformers_overlay_runtime", {})
    overlay_cfg = expected_assets.get("transformers_overlay", {})
    expected_versions = {"transformers": overlay_cfg.get("transformers_version"),
                         "huggingface_hub": overlay_cfg.get("huggingface_hub_version"),
                         "torch": overlay_cfg.get("torch_version")}
    if (overlay_runtime.get("versions") != expected_versions
            or overlay_runtime.get("source_root") != overlay_cfg.get("source_root")):
        raise ValueError("dispatch manifest lacks compatibility overlay runtime provenance")
    draw_ids = sorted(str(d["draw_id"]) for d in cases[0]["_noise_draws"])
    expected_queries = {(c["case_id"], label, draw_id) for c in cases
                        for label in BACKBONES for draw_id in draw_ids}
    if set(dispatch_rows) != expected_queries:
        missing = sorted(expected_queries - set(dispatch_rows))[:3]
        extra = sorted(set(dispatch_rows) - expected_queries)[:3]
        raise ValueError(f"dispatch matrix is not complete; missing={missing}, extra={extra}")
    estimated_steps = len(cases) * len(BACKBONES) * len(draw_ids) * 2 * 24
    step_budget = int(lock.get("max_physical_steps_including_shams", 20000))
    if estimated_steps > step_budget or estimated_steps > 20000:
        raise ValueError(f"branch plan exceeds bounded CPU budget: estimated {estimated_steps}, locked {step_budget}, hard cap 20000")
    input_meta = dispatch_meta.get("query_inputs_archive")
    if not input_meta:
        raise ValueError("dispatch manifest lacks saved query input images/states")
    input_path = require_file(input_meta, "query input archive")
    query_inputs = np.load(input_path, allow_pickle=False)
    input_by_case, query_row_by_case = {}, {}
    for query in dispatch_meta["queries"]:
        cid = query["case_id"]
        hashes = (query["input_image_sha256"], query["input_state_sha256"])
        if cid in input_by_case and input_by_case[cid] != hashes:
            raise ValueError(f"paired models/noise draws do not share query inputs: {cid}")
        input_by_case[cid] = hashes
        query_row_by_case.setdefault(cid, query)
    for cid, query in query_row_by_case.items():
        keys = (query["input_image_key"], query["input_state_key"])
        if any(key not in query_inputs.files for key in keys):
            raise ValueError(f"query input arrays absent: {cid}")
        if tuple(array_sha(query_inputs[key]) for key in keys) != input_by_case[cid]:
            raise ValueError(f"query input archive digest mismatch: {cid}")
    captured_input_path = require_file(lock["input_archive"], "captured fork-input archive")
    with np.load(captured_input_path, allow_pickle=False) as z:
        for cid, query in query_row_by_case.items():
            keys = (query["input_image_key"], query["input_state_key"])
            if any(key not in z.files for key in keys):
                raise ValueError(f"CPU-captured input arrays absent: {cid}")
            if any(not np.array_equal(query_inputs[key], z[key]) for key in keys):
                raise ValueError(f"native query input arrays differ from CPU capture: {cid}")
    captured_input_path = require_file(lock["input_archive"], "captured fork-input archive")
    with np.load(captured_input_path, allow_pickle=False) as z:
        for cid, query in query_row_by_case.items():
            keys = (query["input_image_key"], query["input_state_key"])
            if any(key not in z.files for key in keys):
                raise ValueError(f"CPU-captured input arrays absent: {cid}")
            if any(not np.array_equal(query_inputs[key], z[key]) for key in keys):
                raise ValueError(f"native query input arrays differ from CPU capture: {cid}")
    noise_by_case_draw = {}
    expected_ckpts = lock.get("checkpoint_sha256_by_model_seed", {})
    for query in dispatch_meta["queries"]:
        key = (query["case_id"], query["backbone"], query["draw_id"])
        action_key = query["commands_x3_key"]
        x0_key = query["x0_array_key"]
        if action_key not in dispatch_arrays or x0_key not in dispatch_arrays:
            raise ValueError(f"dispatch archive key missing for {key}")
        if array_sha(dispatch_arrays[action_key]) != query["commands_x3_sha256"]:
            raise ValueError(f"native action chunk hash mismatch: {key}")
        if array_sha(dispatch_arrays[x0_key]) != query["x0_sha256"]:
            raise ValueError(f"explicit x0 hash mismatch: {key}")
        ndkey = (query["case_id"], query["draw_id"])
        previous = noise_by_case_draw.setdefault(ndkey, query["x0_sha256"])
        assert_shared_x0(previous, query["x0_sha256"], str(ndkey))
        expected_ckpt = expected_ckpts.get(f"{int(query['training_seed'])}/{query['backbone']}")
        if expected_ckpt and query["checkpoint_sha256"] != expected_ckpt:
            raise ValueError(f"checkpoint hash does not match frozen lock: {query['training_seed']}/{query['backbone']}")
    # Source-policy, source-noise dispatch parity is the stop gate before any physical branch.
    for case in cases:
        key = (case["case_id"], case["source_policy"], "source")
        query = dispatch_rows[key]
        if not query.get("source_action_parity_pass") or float(query["source_action_max_abs_error"]) > float(lock.get("source_action_parity_tolerance", 1e-4)):
            raise RuntimeError(f"native source-action parity gate failed before branching: {case['case_id']}")

    cfg = get_config("aloha", "exp05")
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    summaries, step_rows, sham_rows, gates = [], [], [], []
    try:
        snapshots, traces, continuations = {}, {}, {}
        # Reconstruct all exact fork states first; do not run branches until all preflight gates pass.
        for case in cases:
            trace, fork_state, obs = replay_source_to_fork(env, case, *input_by_case[case["case_id"]])
            snapshots[case["case_id"]] = fork_state
            traces[case["case_id"]] = trace
            continuations[case["case_id"]] = trace["action"][int(case["fork_action_index_zero_based"]) + prefix_count:
                                                              int(case["fork_action_index_zero_based"]) + prefix_count + continuation_count]
            if len(continuations[case["case_id"]]) != continuation_count:
                raise ValueError(f"fixed common continuation is truncated: {case['case_id']}")
        # Run each source-native/source-noise branch first. A physical replay failure halts before alternatives.
        source_results = {}
        for case in cases:
            model = case["source_policy"]
            query = dispatch_rows[(case["case_id"], model, "source")]
            dispatch = dispatch_arrays[query["commands_x3_key"]]
            if dispatch.shape != (16, 14):
                raise ValueError(f"unexpected native dispatch shape: {case['case_id']}/{model}")
            actions = np.concatenate([dispatch[:prefix_count], continuations[case["case_id"]]], axis=0)
            rows, term = run_actions(env, case, traces[case["case_id"]], snapshots[case["case_id"]],
                                     actions, prefix_count, model, "source")
            trace = traces[case["case_id"]]
            fork = int(case["fork_action_index_zero_based"])
            for i, row in enumerate(rows):
                err = float(np.max(np.abs(np.asarray(row["post_agent_state"], np.float32) - trace["next_state"][fork + i])))
                if int(row["reward"]) != int(trace["reward"][fork + i]) or err > float(lock.get("source_replay_state_atol", 1e-6)):
                    raise RuntimeError(f"native source physical replay gate failed: {case['case_id']} step {i + 1}")
            source_expected_s10 = case.get("source_S10_confirmation_action")
            if source_expected_s10 in (None, ""):
                source_expected_s10 = None
            else:
                source_expected_s10 = int(source_expected_s10)
            source_sm = summarize(rows, case["_replayed_pre_fork_residual_s10"], fork,
                                  case["_replayed_source_s10_confirmation"])
            horizon_end = fork + len(rows)
            expected_within_horizon = source_expected_s10 if source_expected_s10 is not None and source_expected_s10 <= horizon_end else None
            if source_sm["primary_s10_confirmation_source_step_1based"] != expected_within_horizon:
                raise RuntimeError(f"native source S10 event disagrees with frozen source outcome: {case['case_id']}")
            # Add pre/post arrays only to the internal comparison record, not the public CSV.
            sham, _ = run_actions(env, case, trace, snapshots[case["case_id"]], actions,
                                  prefix_count, model, "source")
            assert_sham(rows, sham)
            source_results[(case["case_id"], model, "source")] = (model, "source", rows, sham, term)
            gates.append({"case_id": case["case_id"], "native_source_control_pass": True,
                          "native_source_action_parity_max_abs": float(query["source_action_max_abs_error"]),
                          "snapshot_sham_pass": True, "source_replay_all24_state_reward_pass": True})

        for case in cases:
            branch_specs = [(label, draw_id) for label in BACKBONES for draw_id in draw_ids
                            if not (label == case["source_policy"] and draw_id == "source")]
            for backbone, draw_id in branch_specs:
                query = dispatch_rows[(case["case_id"], backbone, draw_id)]
                commands = dispatch_arrays[query["commands_x3_key"]]
                if commands.shape != (16, 14) or not np.isfinite(commands).all():
                    raise ValueError(f"invalid native action chunk: {case['case_id']}/{backbone}/{draw_id}")
                actions = np.concatenate([commands[:prefix_count], continuations[case["case_id"]]], axis=0)
                rows, term = run_actions(env, case, traces[case["case_id"]], snapshots[case["case_id"]],
                                         actions, prefix_count, backbone, draw_id)
                sham, _ = run_actions(env, case, traces[case["case_id"]], snapshots[case["case_id"]],
                                      actions, prefix_count, backbone, draw_id)
                assert_sham(rows, sham)
                source_results[case["case_id"], backbone, draw_id] = (backbone, draw_id, rows, sham, term)

        # Materialize one public row per native branch, plus all direct physical transitions.
        for case in cases:
            for backbone in BACKBONES:
                for draw in draw_ids:
                    item = source_results.get((case["case_id"], backbone, draw))
                    if item is None:
                        continue
                    _, draw_id, rows, sham, term = item
                    sm = summarize(rows, case["_replayed_pre_fork_residual_s10"],
                                   int(case["fork_action_index_zero_based"]),
                                   case["_replayed_source_s10_confirmation"],
                                   prefix_count + continuation_count)
                    manifest_row = {k: case[k] for k in ("case_id", "split", "phase", "pair_outcome",
                                                           "training_seed", "initial_state_id", "source_policy")}
                    manifest_row["selection_cell"] = case.get("selection_cell")
                    manifest_row["event_step"] = case.get("event_step")
                    manifest_row.update({"branch_backbone": backbone, "noise_draw_id": draw,
                        "source_S10_confirmation_action_locked": case.get("source_S10_confirmation_action"),
                        "dispatch_sha256": dispatch_rows[(case["case_id"], backbone, draw)]["commands_x3_sha256"],
                        "common_continuation_source_trace_sha256": case["source_trace_sha256"],
                        "common_continuation_action_count": continuation_count,
                        "snapshot_sham_pass": True, "native_source_control_pass": True,
                        "terminated_or_truncated": bool(term), **sm})
                    summaries.append(manifest_row)
                    step_rows.extend(rows)
                    sham_rows.extend({**r, "record_type": "restored_sham"} for r in sham)
                    step_rows.extend({**r, "record_type": "branch"} for r in rows)
    finally:
        env.close()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "branch_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in summaries for k in r))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summaries)
    with (output / "branch_steps.csv").open("w", newline="", encoding="utf-8") as f:
        rows_out = step_rows + sham_rows
        fields = list(dict.fromkeys(k for r in rows_out for k in r))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_out)
    total = sum(int(r["steps_executed"]) for r in summaries) * 2
    result = {"status": "complete", "verification_claim": False,
        "selection_lock_sha256": sha_file(lock_path), "approval_sha256": sha_file(approval_path),
        "dispatch_manifest_sha256": sha_file(dispatch_manifest_path), "unique_reset_count": len({c["source_reset_state_sha256"] for c in cases}),
        "case_count": len(cases), "native_branch_count": len(summaries), "restore_sham_pairs": len(summaries),
        "physical_steps_including_sham": total, "prefix_actions": prefix_count,
        "common_continuation_actions": continuation_count, "primary_endpoint": lock["primary_endpoint"],
        "archive_exposure_label": lock.get("archive_exposure_label", "exploratory archived-start branch evidence"),
        "missing_strata": lock.get("missing_strata", lock.get("missing_cells", [])),
        "primary_endpoint_denominators": endpoint_denominators(summaries, "primary_s10_status"),
        "new_postfork_only_endpoint_denominators": endpoint_denominators(summaries, "new_postfork_only_s10_status"),
        "source_native_physical_gates": gates, "summary_csv": "branch_summary.csv", "steps_csv": "branch_steps.csv"}
    (output / "run_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Complete {len(summaries)} branches with exact restored shams; steps including sham={total}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--dispatch-manifest", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    cases, prefix, continuation = lock_cases(lock)
    if args.validate_only:
        print(json.dumps({"status": "schema_valid", "case_count": len(cases),
                          "prefix": prefix, "continuation": continuation,
                          "unique_reset_hashes": len({c['source_reset_state_sha256'] for c in cases})}, indent=2))
        return
    if not args.dispatch_manifest or not args.approval or not args.output:
        parser.error("branch execution needs --dispatch-manifest, --approval, and --output")
    run(args.lock.resolve(), args.dispatch_manifest.resolve(), args.output.resolve(), args.approval.resolve())


if __name__ == "__main__":
    main()
