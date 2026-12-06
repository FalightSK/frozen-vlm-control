"""CPU-only derivation of a runnable branch lock from the frozen selector lock.

This verifies archived source replay and captures the exact model inputs. It
does not load checkpoints, query a policy, or execute any post-fork branch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
from configs.registry import get_config
from data.aloha import resize_frame
from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
import aloha_same_state_branches as branch


def safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")


def canonical_lock_sha(lock: dict) -> str:
    value = {k: v for k, v in lock.items() if k != "selection_lock_sha256"}
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def check_input_manifest(lock: dict) -> list[dict]:
    mismatches = []
    for item in lock.get("selection_inputs_manifest", []):
        path = branch.resolve(item["path"])
        if not path.is_file():
            mismatches.append({"path": item["path"], "reason": "missing"})
            continue
        actual_sha = branch.sha_file(path)
        actual_size = path.stat().st_size
        if actual_sha != item["sha256"] or actual_size != int(item.get("size_bytes", actual_size)):
            mismatches.append({"path": item["path"], "expected_sha256": item["sha256"],
                               "actual_sha256": actual_sha, "expected_size_bytes": item.get("size_bytes"),
                               "actual_size_bytes": actual_size})
    if mismatches:
        raise ValueError(f"selection input provenance mismatch: {mismatches[:3]}")
    return lock.get("selection_inputs_manifest", [])


def validate_frozen_selection(lock: dict) -> tuple[list[dict], int, int]:
    if lock.get("schema") != 1 or lock.get("status") != "selection_frozen_pre_capture":
        raise ValueError("expected the frozen pre-capture archive selection lock (schema 1)")
    endpoint = lock.get("primary_endpoint", {})
    measures = lock.get("dispatch_and_proximal_measures", {})
    if (endpoint.get("name") != "s10_by_24" or int(endpoint.get("branch_horizon_actions", -1)) != 24
            or int(endpoint.get("consecutive_table_free_finger_contact_steps", -1)) != 10
            or endpoint.get("exact_predicate") != "right_donor_task_finger_box_contact AND NOT box_table_contact"
            or int(measures.get("native_dispatch_prefix_actions", -1)) != 8
            or int(measures.get("common_archived_continuation_actions", -1)) != 16
            or int(measures.get("proximal_height_gain_window_actions", -1)) != 8
            or float(measures.get("geometric_lift_bottom_clearance_threshold_m", -1)) != 0.02):
        raise ValueError("frozen endpoint or 8+16 action schedule differs from reviewed protocol")
    cases = lock.get("cases", [])
    if not cases or not isinstance(lock.get("missing_strata"), list):
        raise ValueError("selection lock needs cases and explicit missing strata")
    if lock.get("inference_started") or lock.get("simulator_branch_actions_executed"):
        raise ValueError("selector lock already records inference or branch execution")
    actual_ids = {}
    split_by_hash = {}
    for case in cases:
        if case.get("source_replay_status") != "passed":
            raise ValueError(f"source replay not accepted by frozen selector: {case['case_id']}")
        if int(case["fork_action_index_zero_based"]) != 8 * int(case["source_replan_index"]):
            raise ValueError(f"native query boundary phase mismatch: {case['case_id']}")
        if int(case.get("fork_before_action_1based", -1)) != int(case["fork_action_index_zero_based"]) + 1:
            raise ValueError(f"fork action indices disagree: {case['case_id']}")
        if int(case.get("native_chunk_actions", -1)) != 8 or int(case.get("continuation_actions", -1)) != 24:
            raise ValueError(f"branch horizon differs from lock: {case['case_id']}")
        if int(case.get("archived_actions_after_fork", -1)) < 24:
            raise ValueError(f"insufficient archived continuation actions: {case['case_id']}")
        if case.get("previously_inspected_case") and case["split"] != "discovery":
            raise ValueError(f"prior-inspected reset leaks into intervention-naive split: {case['case_id']}")
        sid = int(case["initial_state_id"])
        actual_ids.setdefault(case["split"], set()).add(sid)
        previous = split_by_hash.setdefault(case["reset_state_sha256"], case["split"])
        if previous != case["split"]:
            raise ValueError(f"one physical reset crosses split assignment: {sid}")
    for split, values in lock["unique_reset_ids_by_split"].items():
        if actual_ids.get(split, set()) != {int(v) for v in values}:
            raise ValueError(f"case membership differs from frozen split ID list: {split}")
    if len(set().union(*actual_ids.values())) > int(lock["cap_unique_reset_ids_total"]):
        raise ValueError("selected unique-reset count exceeds the frozen cap")
    return cases, 8, 16


def read_trace(case: dict):
    path = branch.resolve(case["source_trace_path"])
    if not path.is_file() or branch.sha_file(path) != case["source_trace_sha256"]:
        raise ValueError(f"source trace path/hash mismatch: {case['case_id']}")
    with np.load(path, allow_pickle=False) as z:
        ids = z["initial_state_ids"].tolist()
        if ids.count(int(case["initial_state_id"])) != 1:
            raise ValueError(f"source trace start ID missing/nonunique: {case['case_id']}")
        i = ids.index(int(case["initial_state_id"]))
        return {key: z[f"ep{i:04d}_{key}"].copy() for key in ("state", "next_state", "action", "reward")}


def check_source_result(case: dict) -> None:
    path = branch.resolve(case["source_result_path"])
    if not path.is_file() or branch.sha_file(path) != case["source_result_sha256"]:
        raise ValueError(f"source final-test result path/hash mismatch: {case['case_id']}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    ep = [r for r in obj["episodes"] if int(r["initial_state_id"]) == int(case["initial_state_id"])]
    if len(ep) != 1:
        raise ValueError(f"source result start ID missing/nonunique: {case['case_id']}")
    ep = ep[0]
    for field, case_key in (("environment_seed", "source_environment_seed"),
                            ("policy_sampling_seed", "source_policy_sampling_seed"),
                            ("initial_state_sha256", "reset_state_sha256"),
                            ("initial_observation_sha256", "reset_image_sha256")):
        if str(ep[field]) != str(case[case_key]):
            raise ValueError(f"source result {field} mismatch: {case['case_id']}")
    expected_backbone = {"GR00T": "groot", "Qwen": "qwen3vl"}[case["source_policy"]]
    if obj.get("backbone") != expected_backbone:
        raise ValueError(f"source result backbone differs from source policy: {case['case_id']}")
    if obj.get("checkpoint_sha256") != case.get("source_checkpoint_sha256"):
        raise ValueError(f"source result checkpoint hash mismatch: {case['case_id']}")
    if int(obj.get("checkpoint_epoch", -1)) != 250:
        raise ValueError(f"expected epoch-250 source checkpoint: {case['case_id']}")


def capture_checkpoint_config_summary(lock: dict, base_signature: dict, base_task_text: str) -> dict:
    import torch

    signatures, tasks, state_hashes, action_hashes, geometries = {}, set(), set(), set(), set()
    per_model_seed = {}
    for key, relative in lock["checkpoint_path_by_model_seed"].items():
        path = branch.resolve(relative)
        expected_checkpoint = lock["checkpoint_sha256_by_model_seed"][key]
        if not path.is_file() or branch.sha_file(path) != expected_checkpoint:
            raise ValueError(f"checkpoint bytes changed before CPU config capture: {key}")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        cfg = saved.get("cfg")
        if cfg is None:
            raise ValueError(f"checkpoint lacks its saved inference config: {key}")
        signature = branch.non_backbone_config_signature(cfg)
        signature_sha = branch.config_signature_sha(signature)
        state_sha, action_sha = branch.assert_normalization_stats(cfg, lock, key)
        task_text, task_sha = str(cfg.task_text), branch.task_text_sha(cfg)
        geometry = [int(cfg.action_horizon), int(cfg.action_dim), int(cfg.num_flow_steps),
                    int(cfg.inference_horizon)]
        signatures[key] = signature
        tasks.add(task_text)
        state_hashes.add(state_sha)
        action_hashes.add(action_sha)
        geometries.add(tuple(geometry))
        per_model_seed[key] = {
            "checkpoint_sha256": expected_checkpoint, "task_text_sha256": task_sha,
            "state_normalization_stats_sha256": state_sha,
            "action_denormalization_stats_sha256": action_sha,
            "non_backbone_config_signature_sha256": signature_sha,
            "action_geometry": geometry,
        }
        del saved, cfg
    signature_hashes = {branch.config_signature_sha(value) for value in signatures.values()}
    if len(signatures) != 6 or len(signature_hashes) != 1:
        raise ValueError("saved checkpoint non-backbone inference configs differ across the six heads/seeds")
    if len(tasks) != 1 or next(iter(tasks)) != base_task_text:
        raise ValueError("saved checkpoint instruction differs across heads or from the fixed ALOHA task text")
    if len(state_hashes) != 1 or len(action_hashes) != 1:
        raise ValueError("saved checkpoint state/action normalization differs across heads or seeds")
    if geometries != {(16, 14, 3, 8)}:
        raise ValueError(f"saved checkpoint action geometry differs from the native protocol: {geometries}")
    common_signature = signatures[sorted(signatures)[0]]
    training_only_fields = {
        "batch_size": "training batch size only",
        "lr_decay_epochs": "learning-rate training schedule only",
        "min_epochs": "training stopping schedule only",
        "num_epochs": "training schedule only",
        "warmup_steps": "optimizer warmup schedule only",
    }
    active_inference_fields = {
        "canonicalize_padding": "VLM token preprocessing during inference",
        "image_token_id": "image-token identification during inference",
        "vlm_bf16_reduced_precision_reduction": "VLM inference numerical precision",
    }
    differences = []
    for field in sorted(set(base_signature) | set(common_signature)):
        base_value, saved_value = base_signature.get(field, "<missing>"), common_signature.get(field, "<missing>")
        if base_value == saved_value:
            continue
        if field in training_only_fields:
            classification, reason = "training_only", training_only_fields[field]
        elif field in active_inference_fields:
            classification, reason = "active_inference_setting_preserved", active_inference_fields[field]
        else:
            raise ValueError(f"unclassified saved-vs-base config difference requires review: {field}")
        differences.append({"field": field, "base_config_value": base_value,
                            "saved_checkpoint_value": saved_value,
                            "classification": classification, "reason": reason})
    return {
        "source": "saved cfg embedded in the six frozen epoch-250 checkpoint files",
        "common_non_backbone_config_signature": common_signature,
        "common_non_backbone_config_signature_sha256": branch.config_signature_sha(common_signature),
        "per_model_seed": per_model_seed,
        "common_fixed_task_text": base_task_text,
        "common_fixed_task_text_sha256": branch.sha_bytes(base_task_text.encode("utf-8")),
        "state_stats_sha256_unique_count": len(state_hashes),
        "action_stats_sha256_unique_count": len(action_hashes),
        "signature_sha256_unique_count": len(signature_hashes),
        "action_geometry": [16, 14, 3, 8],
        "differences_from_base_configs": differences,
    }


def capture(lock_path: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty capture output: {output}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_lock_sha = branch.sha_file(lock_path)
    if canonical_lock_sha(lock) != lock.get("selection_lock_sha256"):
        raise ValueError("frozen selector lock canonical self-digest mismatch")
    if lock.get("inference_started") or lock.get("simulator_branch_actions_executed"):
        raise ValueError("selector lock already records inference or branch execution")
    check_input_manifest(lock)
    cases, prefix, continuation = validate_frozen_selection(lock)
    if prefix != 8 or continuation != 16:
        raise ValueError("selector lock does not specify the reviewed 8+16 branch schedule")
    base_cfgs = {label: get_config("aloha", exp) for label, exp in
                 (("GR00T", "exp05"), ("Qwen", "exp06"))}
    task_texts = {label: str(cfg.task_text) for label, cfg in base_cfgs.items()}
    signatures = {label: branch.non_backbone_config_signature(cfg) for label, cfg in base_cfgs.items()}
    if len(set(task_texts.values())) != 1 or len({branch.config_signature_sha(v) for v in signatures.values()}) != 1:
        raise ValueError("base GR00T/Qwen task instruction or non-backbone config differs")
    common_task_text = next(iter(task_texts.values()))
    checkpoint_config_summary = capture_checkpoint_config_summary(lock, signatures["GR00T"], common_task_text)
    common_config_signature = checkpoint_config_summary["common_non_backbone_config_signature"]
    model_asset_provenance = branch.build_model_asset_provenance()
    for case in cases:
        if int(case.get("native_chunk_actions", -1)) != 8 or int(case.get("continuation_actions", -1)) != 24:
            raise ValueError(f"case action-count recipe mismatch: {case['case_id']}")
        if int(case.get("archived_actions_after_fork", -1)) < 24:
            raise ValueError(f"case lacks a full 24-action source continuation: {case['case_id']}")
        check_source_result(case)

    # Verify every model checkpoint and config/normalization source pin before GPU queries.
    for key, relative in lock["checkpoint_path_by_model_seed"].items():
        p = branch.resolve(relative)
        if not p.is_file() or branch.sha_file(p) != lock["checkpoint_sha256_by_model_seed"][key]:
            raise ValueError(f"checkpoint archive hash mismatch for {key}")
    config_paths = {"registry": "configs/registry.py", "base": "configs/base_config.py",
                    "groot_aloha": "configs/aloha/exp05_groot_transfer.py",
                    "qwen_aloha": "configs/aloha/exp06_qwen3vl_transfer.py"}
    for key, path_text in config_paths.items():
        if branch.sha_file(ROOT / path_text) != lock["config_source_sha256"][key]:
            raise ValueError(f"config source hash mismatch: {path_text}")

    cfg = base_cfgs["GR00T"]
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    input_arrays, derived_cases, capture_rows = {}, [], []
    try:
        for source_case in cases:
            case = dict(source_case)
            trace = read_trace(case)
            if len(trace["action"]) != int(case["source_saved_action_count"]):
                raise ValueError(f"source action count differs from result lock: {case['case_id']}")
            fork = int(case["fork_action_index_zero_based"])
            if fork + 24 > len(trace["action"]):
                raise ValueError(f"source trace has fewer than 24 actions after fork: {case['case_id']}")
            obs, _ = env.reset(seed=int(case["source_environment_seed"]))
            model, data = env.unwrapped._env.physics.model, env.unwrapped._env.physics.data
            reset_state_hash = _mujoco_state_sha256(data)
            reset_image_hash = _observation_image_sha256(obs["pixels"]["top"])
            if reset_state_hash != case["reset_state_sha256"] or reset_image_hash != case["reset_image_sha256"]:
                raise ValueError(f"source reset hashes differ during exact replay: {case['case_id']}")
            free_streak = 0
            s10_confirmation_before_fork = None
            for t in range(fork):
                if not np.allclose(np.asarray(obs["agent_pos"], np.float32), trace["state"][t], atol=1e-6, rtol=0):
                    raise ValueError(f"archived pre-action state mismatch {case['case_id']} at {t + 1}")
                obs, reward, term, trunc, _ = env.step(np.asarray(trace["action"][t], np.float32))
                if int(reward) != int(trace["reward"][t]) or not np.allclose(
                        np.asarray(obs["agent_pos"], np.float32), trace["next_state"][t], atol=1e-6, rtol=0):
                    raise ValueError(f"archived post-action state/reward mismatch {case['case_id']} at {t + 1}")
                right, _left, table = branch.contact_row(model, data)
                free_streak = free_streak + 1 if right and not table else 0
                if free_streak >= 10 and s10_confirmation_before_fork is None:
                    s10_confirmation_before_fork = t + 1
                if term or trunc:
                    raise ValueError(f"archived episode ended before selected fork: {case['case_id']}")
            if not np.allclose(np.asarray(obs["agent_pos"], np.float32), trace["state"][fork], atol=1e-6, rtol=0):
                raise ValueError(f"fork pre-action state differs from source archive: {case['case_id']}")
            declared_s10 = case.get("source_S10_confirmation_action")
            if declared_s10 in (None, ""):
                declared_s10 = None
            else:
                declared_s10 = int(declared_s10)
            if s10_confirmation_before_fork is not None:
                raise ValueError(f"selected branch fork follows source S10 confirmation: {case['case_id']}")
            if declared_s10 is not None and declared_s10 <= fork:
                raise ValueError(f"frozen source S10 event is not after selected fork: {case['case_id']}")
            image = np.asarray(resize_frame(np.asarray(obs["pixels"]["top"]), cfg.aloha_img_w,
                                            cfg.aloha_img_h), dtype=np.uint8).copy()
            state = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            image_sha, state_sha = branch.array_sha(image), branch.array_sha(state)
            if case.get("fork_resized_image_sha256") and image_sha != case["fork_resized_image_sha256"]:
                raise ValueError(f"selector fork image hash mismatch: {case['case_id']}")
            if case.get("fork_agent_state_sha256") and state_sha != case["fork_agent_state_sha256"]:
                raise ValueError(f"selector fork agent state hash mismatch: {case['case_id']}")
            image_key, state_key = f"input_image__{safe(case['case_id'])}", f"input_state__{safe(case['case_id'])}"
            action_key = f"source_actions__{safe(case['case_id'])}"
            source_chunk = np.asarray(trace["action"][fork:fork + 8], dtype=np.float32).copy()
            input_arrays[image_key] = image
            input_arrays[state_key] = state
            input_arrays[action_key] = source_chunk
            fork_state_hash = branch.array_sha(branch.integration_state(model, data))
            fork_simulator_hash = _mujoco_state_sha256(data)
            case.update({
                "environment_seed": int(case["source_environment_seed"]),
                "policy_sampling_seed": int(case["source_policy_sampling_seed"]),
                "source_reset_state_sha256": case["reset_state_sha256"],
                "source_reset_raw_image_sha256": case["reset_image_sha256"],
                "source_result_json_path": case["source_result_path"],
                "source_result_json_sha256": case["source_result_sha256"],
                "fork_resized_image_sha256": image_sha,
                "fork_agent_state_sha256": state_sha,
                "input_image_key": image_key, "input_state_key": state_key,
                "input_image_sha256": image_sha, "input_state_sha256": state_sha,
                "source_action_chunk_key": action_key,
                "source_action_chunk_sha256": branch.array_sha(source_chunk),
                "source_action_chunk_shape": list(source_chunk.shape),
                "fork_integration_state_sha256": fork_state_hash,
                "fork_simulator_state_sha256": fork_simulator_hash,
                "pre_fork_residual_table_free_donor_contact_streak": int(free_streak),
                "source_s10_confirmation_step_replayed_before_fork": s10_confirmation_before_fork,
                "source_S10_confirmation_action_locked": declared_s10,
                "source_replay_rows_verified": fork,
                "source_replay_state_reward_gate_pass": True,
                "input_capture_status": "verified_cpu_archived_action_replay",
            })
            derived_cases.append(case)
            capture_rows.append({"case_id": case["case_id"], "split": case["split"], "phase": case["phase"],
                "training_seed": int(case["training_seed"]), "initial_state_id": int(case["initial_state_id"]),
                "source_policy": case["source_policy"], "source_step_index0": fork,
                "source_replan_index": int(case["source_replan_index"]), "verified_replay_rows": fork,
                "reset_state_sha256": reset_state_hash, "reset_raw_image_sha256": reset_image_hash,
                "fork_image_sha256": image_sha, "fork_agent_state_sha256": state_sha,
                "fork_integration_state_sha256": fork_state_hash,
                "pre_fork_residual_table_free_donor_contact_streak": int(free_streak),
                "source_s10_confirmation_step_before_fork": s10_confirmation_before_fork,
                "source_S10_confirmation_action_locked": declared_s10,
                "source_action_chunk_sha256": branch.array_sha(source_chunk)})
    finally:
        env.close()

    output.mkdir(parents=True, exist_ok=True)
    input_path = output / "query_inputs.npz"
    np.savez_compressed(input_path, **input_arrays)
    input_spec = {"path": str(input_path.resolve()), "sha256": branch.sha_file(input_path)}
    source_lock_spec = {"path": str(lock_path.resolve()), "sha256": actual_lock_sha,
                        "declared_canonical_sha256": lock["selection_lock_sha256"]}
    code_hashes = {relative: branch.sha_file(path)
                   for relative, path in branch.code_source_paths().items()}
    deterministic_protocol = {
        "function": "scripts.evaluate.deterministic_inference",
        "source_sha256": code_hashes["scripts/evaluate.py"],
        "cublas_workspace_config": ":4096:8", "deterministic_algorithms": True,
        "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
        "cudnn_benchmark": False, "cudnn_deterministic": True,
    }
    runnable = {
        "schema": "aloha_same_state_branch_v1", "status": "ready_for_independent_review",
        "source_selection_lock": source_lock_spec,
        "source_selection_schema": int(lock["schema"]), "source_protocol_id": lock["protocol_id"],
        "source_protocol_sha256": lock["protocol_sha256"],
        "selection_criteria": lock["selection_criteria"],
        "selection_inputs_manifest": lock["selection_inputs_manifest"],
        "selection_lock_membership_case_ids": [c["case_id"] for c in cases],
        "cap_unique_reset_ids_total": int(lock["cap_unique_reset_ids_total"]),
        "unique_reset_ids_by_split": lock["unique_reset_ids_by_split"],
        "missing_strata": lock["missing_strata"], "archive_exposure_label": lock["archive_exposure"],
        "input_archive": input_spec,
        "prefix_action_count": 8, "common_continuation_action_count": 16,
        "primary_endpoint": lock["primary_endpoint"],
        "dispatch_and_proximal_measures": lock["dispatch_and_proximal_measures"],
        "source_action_parity_tolerance": 1e-4, "source_replay_state_atol": 1e-6,
        "max_physical_steps_including_shams": min(20000, len(derived_cases) * 2 * 2 * 2 * 24),
        "checkpoint_sha256_by_model_seed": lock["checkpoint_sha256_by_model_seed"],
        "checkpoint_path_by_model_seed": lock["checkpoint_path_by_model_seed"],
        "state_normalization_sha256_by_model_seed": lock["state_normalization_sha256_by_model_seed"],
        "action_denormalization_sha256_by_model_seed": lock["action_denormalization_sha256_by_model_seed"],
        "common_fixed_task_text": common_task_text,
        "common_fixed_task_text_sha256": branch.sha_bytes(common_task_text.encode("utf-8")),
        "common_non_backbone_config_signature": common_config_signature,
        "common_non_backbone_config_signature_sha256": checkpoint_config_summary["common_non_backbone_config_signature_sha256"],
        "checkpoint_config_summary": checkpoint_config_summary,
        "deterministic_inference_protocol": deterministic_protocol,
        "model_asset_provenance": model_asset_provenance,
        "config_source_sha256": lock["config_source_sha256"],
        "code_sha256": code_hashes,
        "noise_protocol": lock["noise_protocol"],
        "capture_performed_cpu_only": True, "model_inference_performed": False,
        "simulator_branch_actions_executed": False, "verification_claim": False,
        "cases": derived_cases,
    }
    lock_out = output / "runnable_lock.json"
    lock_out.write_text(json.dumps(runnable, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "status": "cpu_capture_complete_waiting_for_independent_review",
        "source_selection_lock": source_lock_spec,
        "runnable_lock": {"path": str(lock_out.resolve()), "sha256": branch.sha_file(lock_out)},
        "query_inputs_archive": input_spec, "selection_case_count": len(cases),
        "unique_reset_ids_by_split": lock["unique_reset_ids_by_split"],
        "missing_strata": lock["missing_strata"], "model_inference_performed": False,
        "model_asset_provenance_source_lock": model_asset_provenance["source_protocol_lock"],
        "checkpoint_config_summary": checkpoint_config_summary,
        "model_asset_count": len(model_asset_provenance["model_asset_sha256"]),
        "overlay_source_file_count": len(model_asset_provenance["overlay_source_sha256"]),
        "simulator_branch_actions_executed": False, "code_sha256": code_hashes,
        "cases": capture_rows,
    }
    (output / "capture_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "cases": len(cases),
                      "runnable_lock_sha256": manifest["runnable_lock"]["sha256"],
                      "output": str(output.resolve())}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-lock", type=Path,
                        default=ROOT / "docs/analysis/aloha_pickup_stages/selection_lock.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/analysis/aloha_pickup_stages/runnable_v1")
    args = parser.parse_args()
    capture(args.selection_lock.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
