"""Produce paired native ALOHA dispatches for an independently approved lock.

The only model queries are the frozen native heads on replayed archived states,
using a shared source-reconstructed draw and one predeclared repeat draw.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch
from PIL import Image
from configs.registry import get_config
from data.aloha import resize_frame
from experiment_protocol import cache_config, seed_everything
import aloha_same_state_branches as branch

FLOW_SCRIPT = ROOT / "asset/tmp_analysis/flow_head_inspection_v1/run_flow_head_inspection.py"
spec = importlib.util.spec_from_file_location("flow_head_runner", FLOW_SCRIPT)
flow = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(flow)

HEADS = {"GR00T": "groot", "Qwen": "qwen3vl"}


def safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")


def json_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def result_spec(case: dict) -> tuple[Path, str]:
    for pkey, hkey in (("result_json_path", "result_json_sha256"),
                       ("source_result_json_path", "source_result_json_sha256"),
                       ("final_test_json_path", "final_test_json_sha256")):
        if case.get(pkey) and case.get(hkey):
            return branch.resolve(case[pkey]), case[hkey]
    raise ValueError(f"source final-test result path/hash missing: {case['case_id']}")


def validate_source_result(case: dict) -> None:
    path, expected = result_spec(case)
    if not path.is_file() or branch.sha_file(path) != expected:
        raise ValueError(f"source final-test JSON hash mismatch: {case['case_id']}")
    result = json.loads(path.read_text(encoding="utf-8"))
    episodes = [e for e in result["episodes"] if int(e["initial_state_id"]) == int(case["initial_state_id"])]
    if len(episodes) != 1:
        raise ValueError(f"source result start ID absent/nonunique: {case['case_id']}")
    ep = episodes[0]
    checks = (("environment_seed", "environment_seed"),
              ("policy_sampling_seed", "policy_sampling_seed"),
              ("source_reset_state_sha256", "initial_state_sha256"),
              ("source_reset_raw_image_sha256", "initial_observation_sha256"))
    for case_key, result_key in checks:
        if case_key in case and case[case_key] is not None and str(case[case_key]) != str(ep[result_key]):
            raise ValueError(f"source final-test {case_key} mismatch: {case['case_id']}")


def explicit_x0(case: dict, draw: dict, cfg, device: str):
    draw_id = str(draw["draw_id"])
    if draw_id == "source":
        seed = int(case["policy_sampling_seed"])
        skipped = int(case["source_replan_index"])
        origin = "source_policy_seed_reconstructed_at_replan"
    else:
        seed = int(draw["noise_seed"])
        skipped = int(draw.get("draws_skipped_before_x0", 0))
        origin = "predeclared_independent_repeat_seed"
    shape = (1, int(cfg.action_horizon), int(cfg.action_dim))
    seed_everything(seed)
    for _ in range(skipped):
        torch.randn(shape, device=device, dtype=torch.float32)
    x0 = torch.randn(shape, device=device, dtype=torch.float32)
    meta = {"draw_id": draw_id, "seed": seed, "draws_skipped_before_x0": skipped,
            "origin": origin, "shape": list(shape), "device": str(device), "dtype": "float32",
            "x0_sha256": branch.array_sha(x0.detach().cpu().numpy())}
    return x0, meta


def approval_guard(lock_path: Path, approval_path: Path):
    if not approval_path.is_file():
        raise PermissionError(f"no independent lock approval at {approval_path}")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if (approval.get("status") != "approved_for_query_and_branch"
            or approval.get("selection_lock_sha256") != branch.sha_file(lock_path)):
        raise PermissionError("approval does not cover these exact selection-lock bytes")
    return approval


def verify_code_pins(lock: dict) -> None:
    paths = branch.code_source_paths()
    pins = lock.get("code_sha256", {})
    if set(pins) != set(paths):
        raise ValueError("runnable-lock code pins do not cover the complete native-query source set")
    for name, path in paths.items():
        actual = branch.sha_file(path)
        if not pins.get(name) or actual != pins[name]:
            raise ValueError(f"{name} source differs from runnable-lock pin: expected={pins.get(name)}, actual={actual}")


def verify_overlay_runtime(lock: dict) -> dict:
    overlay = lock.get("model_asset_provenance", {}).get("transformers_overlay", {})
    root = Path(overlay.get("source_root", "")).resolve()
    configured_root = Path(os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT", "")).resolve()
    if not root.is_dir() or configured_root != root:
        raise RuntimeError("native query must run through the exact locked Transformers overlay launcher")
    import transformers
    import huggingface_hub
    modules = {"transformers": transformers, "huggingface_hub": huggingface_hub}
    expected = {"transformers": overlay.get("transformers_version"),
                "huggingface_hub": overlay.get("huggingface_hub_version"), "torch": overlay.get("torch_version")}
    observed = {"transformers": str(transformers.__version__),
                "huggingface_hub": str(huggingface_hub.__version__), "torch": str(torch.__version__)}
    if observed != expected:
        raise RuntimeError(f"native query runtime differs from locked overlay: expected={expected}, observed={observed}")
    for name, module in modules.items():
        if not Path(module.__file__).resolve().is_relative_to((root / name).resolve()):
            raise RuntimeError(f"{name} was not loaded from the locked compatibility overlay")
    return {"source_root": root.as_posix(), "versions": observed}


def enable_deterministic_inference(lock: dict) -> dict:
    protocol = lock.get("deterministic_inference_protocol", {})
    if (protocol.get("function") != "scripts.evaluate.deterministic_inference"
            or protocol.get("source_sha256") != lock.get("code_sha256", {}).get("scripts/evaluate.py")):
        raise ValueError("runnable lock lacks the pinned deterministic-inference implementation")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != protocol.get("cublas_workspace_config"):
        raise RuntimeError("native query launcher did not set the locked CUBLAS workspace before importing Torch")
    from scripts.evaluate import deterministic_inference
    deterministic_inference()
    observed = {
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }
    expected = {k: protocol[k] for k in observed}
    if observed != expected:
        raise RuntimeError(f"native query deterministic settings differ from locked protocol: {observed}")
    return observed


def checkpoint_config_preflight(lock: dict, train_seeds: set[int]) -> dict:
    expected_signature = lock.get("common_non_backbone_config_signature")
    expected_signature_sha = lock.get("common_non_backbone_config_signature_sha256")
    expected_task = lock.get("common_fixed_task_text")
    expected_task_sha = lock.get("common_fixed_task_text_sha256")
    if not expected_signature or not expected_signature_sha or expected_task is None or not expected_task_sha:
        raise ValueError("runnable lock lacks the fixed instruction/config signature")
    if branch.config_signature_sha(expected_signature) != expected_signature_sha:
        raise ValueError("runnable-lock common config signature digest mismatch")
    if branch.sha_bytes(expected_task.encode("utf-8")) != expected_task_sha:
        raise ValueError("runnable-lock fixed task instruction digest mismatch")
    records, task_texts, state_hashes, action_hashes, signature_hashes = {}, set(), set(), set(), set()
    expected_checkpoints = lock.get("checkpoint_sha256_by_model_seed", {})
    checkpoint_paths = lock.get("checkpoint_path_by_model_seed", {})
    locked_configs = lock.get("checkpoint_config_summary", {}).get("per_model_seed", {})
    if set(locked_configs) != {f"{seed}/{head}" for seed in train_seeds for head in HEADS}:
        raise ValueError("runnable lock lacks the six checkpoint-derived config summaries")
    for head_label, backbone in HEADS.items():
        for seed in sorted(train_seeds):
            key = f"{seed}/{head_label}"
            if key not in expected_checkpoints or key not in checkpoint_paths:
                raise ValueError(f"runnable lock lacks selected checkpoint path/hash: {key}")
            checkpoint_path = branch.resolve(checkpoint_paths[key])
            if not checkpoint_path.is_file() or branch.sha_file(checkpoint_path) != expected_checkpoints[key]:
                raise ValueError(f"selected checkpoint bytes differ from frozen lock: {key}")
            cfg, checkpoint, result = flow.probe.checkpoint_cfg("aloha", backbone, seed)
            if result.get("checkpoint_sha256") != expected_checkpoints[key]:
                raise ValueError(f"checkpoint result metadata differs from frozen lock: {key}")
            state_sha, action_sha = branch.assert_normalization_stats(cfg, lock, key)
            task_text = str(cfg.task_text)
            task_sha = branch.task_text_sha(cfg)
            signature = branch.non_backbone_config_signature(cfg)
            signature_sha = branch.config_signature_sha(signature)
            if task_text != expected_task or task_sha != expected_task_sha:
                raise ValueError(f"checkpoint task instruction differs from frozen common instruction: {key}")
            if signature != expected_signature or signature_sha != expected_signature_sha:
                raise ValueError(f"checkpoint non-backbone config differs from frozen common signature: {key}")
            geometry = (int(cfg.action_horizon), int(cfg.action_dim), int(cfg.num_flow_steps),
                        int(cfg.inference_horizon))
            if geometry != (16, 14, 3, 8):
                raise ValueError(f"unexpected native ALOHA action/head geometry: {key} {geometry}")
            locked_config = locked_configs[key]
            if (locked_config.get("checkpoint_sha256") != expected_checkpoints[key]
                    or locked_config.get("task_text_sha256") != task_sha
                    or locked_config.get("state_normalization_stats_sha256") != state_sha
                    or locked_config.get("action_denormalization_stats_sha256") != action_sha
                    or locked_config.get("non_backbone_config_signature_sha256") != signature_sha
                    or locked_config.get("action_geometry") != list(geometry)):
                raise ValueError(f"checkpoint config preflight differs from its captured per-model lock: {key}")
            records[key] = {"checkpoint_sha256": expected_checkpoints[key],
                            "task_text_sha256": task_sha, "state_normalization_stats_sha256": state_sha,
                            "action_denormalization_stats_sha256": action_sha,
                            "non_backbone_config_signature_sha256": signature_sha,
                            "action_geometry": list(geometry)}
            task_texts.add(task_text)
            state_hashes.add(state_sha)
            action_hashes.add(action_sha)
            signature_hashes.add(signature_sha)
            del checkpoint, cfg
    expected_keys = {f"{seed}/{head}" for seed in train_seeds for head in HEADS}
    if set(records) != expected_keys:
        raise ValueError("config preflight did not cover both heads at every selected training seed")
    if not (len(task_texts) == len(state_hashes) == len(action_hashes) == len(signature_hashes) == 1):
        raise ValueError("paired checkpoints differ in task text, normalization stats, or common head config")
    return {"status": "passed_before_model_query", "model_seed_count": len(records),
            "task_text": expected_task, "task_text_sha256": expected_task_sha,
            "non_backbone_config_signature": expected_signature,
            "non_backbone_config_signature_sha256": expected_signature_sha,
            "normalization_stats_common_across_all_model_seeds": True,
            "per_model_seed": records}


def run(lock_path: Path, approval_path: Path, output: Path, device="cuda"):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty query output: {output}")
    approval = approval_guard(lock_path, approval_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    verify_code_pins(lock)
    overlay_runtime = verify_overlay_runtime(lock)
    model_asset_verification = branch.verify_model_asset_provenance(lock)
    deterministic_runtime = enable_deterministic_inference(lock)
    cases, prefix, continuation = branch.lock_cases(lock)
    if prefix != 8 or continuation != 16:
        raise ValueError("unexpected locked ALOHA branch horizons")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("native dispatch query requires the approved CUDA runtime")
    draw_ids = {str(d["draw_id"]) for d in cases[0]["_noise_draws"]}
    if draw_ids != {"source", "repeat"}:
        raise ValueError("noise schedule must name its reconstructed and repeat draws 'source' and 'repeat'")
    selected_training_seeds = {int(c["training_seed"]) for c in cases}
    capture_input_path = branch.require_file(lock["input_archive"], "captured fork-input archive")
    with np.load(capture_input_path, allow_pickle=False) as z:
        capture_input_arrays = {key: z[key].copy() for key in z.files}

    # Reconstruct exact source forks before loading any checkpoint or querying a model.
    cfg_replay = get_config("aloha", "exp05")
    env = gym.make(cfg_replay.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg_replay.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    observations, traces = {}, {}
    try:
        for case in cases:
            validate_source_result(case)
            trace, _snapshot, obs = branch.replay_source_to_fork(env, case, None, None)
            fork = int(case["fork_action_index_zero_based"])
            source_actions = trace["action"][fork:fork + prefix]
            if len(source_actions) != prefix:
                raise ValueError(f"source trace lacks the native dispatch prefix: {case['case_id']}")
            if case.get("source_action_chunk_sha256") and branch.array_sha(source_actions) != case["source_action_chunk_sha256"]:
                raise ValueError(f"locked source action prefix hash mismatch: {case['case_id']}")
            image = np.asarray(resize_frame(np.asarray(obs["pixels"]["top"]), cfg_replay.aloha_img_w,
                                            cfg_replay.aloha_img_h), dtype=np.uint8).copy()
            state = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            image_key, state_key = case["input_image_key"], case["input_state_key"]
            action_key = case["source_action_chunk_key"]
            if any(key not in capture_input_arrays for key in (image_key, state_key, action_key)):
                raise ValueError(f"captured input archive lacks fork arrays: {case['case_id']}")
            captured_image, captured_state = capture_input_arrays[image_key], capture_input_arrays[state_key]
            captured_actions = capture_input_arrays[action_key]
            if (branch.array_sha(image) != case["input_image_sha256"]
                    or branch.array_sha(state) != case["input_state_sha256"]
                    or not np.array_equal(image, captured_image)
                    or not np.array_equal(state, captured_state)
                    or not np.array_equal(source_actions[:prefix], captured_actions)):
                raise ValueError(f"replayed fork image/state/action prefix differs from CPU-captured input: {case['case_id']}")
            image, state = captured_image.copy(), captured_state.copy()
            observations[case["case_id"]] = (image, state, branch.array_sha(image), branch.array_sha(state))
            traces[case["case_id"]] = (trace, source_actions)
    finally:
        env.close()

    # Validate every checkpoint/config pair and cross-head invariant before the first model query.
    config_preflight = checkpoint_config_preflight(lock, selected_training_seeds)

    input_arrays, dispatch_arrays, query_rows = {}, {}, []
    x0_by_case_draw = {}
    expected_checkpoints = lock.get("checkpoint_sha256_by_model_seed", {})
    config_hashes = {}
    for head_label, backbone in HEADS.items():
        print(f"[query] native {head_label}", flush=True)
        for train_seed in sorted({int(c["training_seed"]) for c in cases}):
            matching = [c for c in cases if int(c["training_seed"]) == train_seed]
            vlm, head, cfg, result = flow.probe.load_modules("aloha", backbone, train_seed, device)
            checkpoint_sha = result["checkpoint_sha256"]
            expected = expected_checkpoints.get(f"{train_seed}/{head_label}")
            if expected and checkpoint_sha != expected:
                raise ValueError(f"checkpoint hash differs from frozen lock: {train_seed}/{head_label}")
            stats_key = f"{train_seed}/{head_label}"
            state_stats_sha, action_stats_sha = branch.assert_normalization_stats(cfg, lock, stats_key)
            runtime_signature = branch.non_backbone_config_signature(cfg)
            if (str(cfg.task_text) != lock["common_fixed_task_text"]
                    or branch.task_text_sha(cfg) != lock["common_fixed_task_text_sha256"]
                    or runtime_signature != lock["common_non_backbone_config_signature"]):
                raise ValueError(f"loaded model config drifted after successful preflight: {stats_key}")
            if (int(cfg.action_horizon), int(cfg.action_dim), int(cfg.num_flow_steps), int(cfg.inference_horizon)) != (16, 14, 3, 8):
                raise ValueError(f"unexpected native ALOHA model geometry: {train_seed}/{head_label}")
            config_hashes[f"{train_seed}/{head_label}"] = json_sha(cache_config(cfg))
            for case in matching:
                cid = case["case_id"]
                image, state, image_sha, state_sha = observations[cid]
                pil = Image.fromarray(image, mode="RGB")
                tokens, image_mask, valid_mask = flow.probe.encode(vlm, [pil], [str(cfg.task_text)], device)
                if tokens.ndim != 3 or tokens.shape[0] != 1:
                    raise ValueError(f"unexpected native encoder output: {cid}/{head_label}")
                state_norm = flow.normalize_state("aloha", state, cfg)
                state_t = torch.from_numpy(state_norm).unsqueeze(0).to(device)
                mask = image_mask.bool()
                image_key, state_key = case["input_image_key"], case["input_state_key"]
                input_arrays[image_key] = image
                input_arrays[state_key] = state
                source_action = traces[cid][1]
                for draw in case["_noise_draws"]:
                    draw_id = str(draw["draw_id"])
                    x0, noise_meta = explicit_x0(case, draw, cfg, device)
                    x0_key = f"x0__{safe(cid)}__{draw_id}"
                    x0_array = x0[0].detach().float().cpu().numpy().copy()
                    if draw_id in {"source", "repeat"}:
                        expected_x0 = x0_by_case_draw.get((cid, draw_id))
                        if expected_x0 is None:
                            x0_by_case_draw[(cid, draw_id)] = (noise_meta["x0_sha256"], x0_array.copy())
                        else:
                            branch.assert_shared_x0(expected_x0[0], noise_meta["x0_sha256"],
                                                    f"{cid}/{draw_id}", expected_x0[1], x0_array)
                        if not any(key == x0_key for key in dispatch_arrays):
                            dispatch_arrays[x0_key] = x0_array
                    with torch.no_grad():
                        sampled, randn_calls = flow.native_sample_with_x0(head, tokens, state_t, mask,
                                                                          int(cfg.num_flow_steps), x0)
                    if randn_calls != 1:
                        raise RuntimeError(f"native sample did not consume exactly one explicit x0: {cid}/{head_label}/{draw_id}")
                    raw = sampled[0].detach().float().cpu().numpy().copy()
                    commands = flow.native_commands("aloha", raw[None, ...], cfg)[0].astype(np.float32, copy=True)
                    if commands.shape != (16, 14) or not np.isfinite(commands).all():
                        raise ValueError(f"invalid native command output: {cid}/{head_label}/{draw_id}")
                    action_key = f"commands_x3__{safe(cid)}__{backbone}__{draw_id}"
                    dispatch_arrays[action_key] = commands
                    max_error, parity_pass = None, None
                    if head_label == case["source_policy"] and draw_id == "source":
                        max_error = float(np.max(np.abs(commands[:prefix] - source_action)))
                        parity_pass = max_error <= float(lock.get("source_action_parity_tolerance", 1e-4))
                    query_rows.append({
                        "case_id": cid, "split": case["split"], "phase": case["phase"],
                        "selection_cell": case.get("selection_cell"), "pair_outcome": case["pair_outcome"],
                        "training_seed": train_seed, "initial_state_id": int(case["initial_state_id"]),
                        "source_policy": case["source_policy"], "backbone": head_label, "draw_id": draw_id,
                        "event_step": case.get("event_step"), "fork_action_index_zero_based": int(case["fork_action_index_zero_based"]),
                        "source_replan_index": int(case["source_replan_index"]),
                        "commands_x3_key": action_key, "commands_x3_sha256": branch.array_sha(commands),
                        "commands_x3_shape": list(commands.shape), "input_image_key": image_key,
                        "input_state_key": state_key, "input_image_sha256": image_sha,
                        "input_state_sha256": state_sha, "normalized_state_sha256": branch.array_sha(state_norm),
                        "x0_array_key": x0_key, "x0_sha256": noise_meta["x0_sha256"],
                        "x0_seed": noise_meta["seed"], "x0_origin": noise_meta["origin"],
                        "x0_draws_skipped": noise_meta["draws_skipped_before_x0"],
                        "native_randn_calls": randn_calls, "checkpoint_sha256": checkpoint_sha,
                        "state_normalization_stats_sha256": state_stats_sha,
                        "action_denormalization_stats_sha256": action_stats_sha,
                        "config_sha256": config_hashes[f"{train_seed}/{head_label}"],
                        "action_mean": [float(v) for v in cfg.action_mean],
                        "action_std": [float(v) for v in cfg.action_std],
                        "source_action_chunk_sha256": branch.array_sha(source_action),
                        "source_action_max_abs_error": max_error,
                        "source_action_parity_pass": parity_pass,
                    })
            del head, vlm
            torch.cuda.empty_cache()

    output.mkdir(parents=True, exist_ok=True)
    dispatch_path = output / "native_dispatches.npz"
    input_path = output / "query_inputs.npz"
    np.savez_compressed(dispatch_path, **dispatch_arrays)
    np.savez_compressed(input_path, **input_arrays)
    dispatch_meta = {
        "schema": "aloha_native_dispatches_v1", "status": "queries_complete",
        "selection_lock_sha256": branch.sha_file(lock_path),
        "approval_sha256": branch.sha_file(approval_path),
        "producer_source_sha256": branch.sha_file(Path(__file__)),
        "branch_consumer_source_sha256": branch.sha_file(Path(branch.__file__)),
        "dispatch_archive": {"path": str(dispatch_path), "sha256": branch.sha_file(dispatch_path)},
        "query_inputs_archive": {"path": str(input_path), "sha256": branch.sha_file(input_path)},
        "query_count": len(query_rows), "case_count": len(cases),
        "paired_heads_share_explicit_noise": True,
        "source_action_parity_passed": all(r["source_action_parity_pass"] is not False for r in query_rows),
        "checkpoint_sha256_by_model_seed": expected_checkpoints,
        "observed_config_sha256_by_model_seed": config_hashes,
        "config_preflight": config_preflight,
        "common_fixed_task_text": lock["common_fixed_task_text"],
        "common_fixed_task_text_sha256": lock["common_fixed_task_text_sha256"],
        "common_non_backbone_config_signature_sha256": lock["common_non_backbone_config_signature_sha256"],
        "model_asset_provenance_verified": model_asset_verification,
        "transformers_overlay_runtime": overlay_runtime,
        "deterministic_inference_runtime": deterministic_runtime,
        "runtime": {"python": sys.version, "torch": str(torch.__version__),
                     "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
        "selection_omissions": lock.get("missing_strata", lock.get("missing_cells", [])),
        "queries": query_rows,
    }
    meta_path = output / "dispatch_manifest.json"
    meta_path.write_text(json.dumps(dispatch_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": dispatch_meta["status"], "queries": len(query_rows),
                      "source_action_parity_passed": dispatch_meta["source_action_parity_passed"],
                      "manifest": str(meta_path)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--approval", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.lock.resolve(), args.approval.resolve(), args.output.resolve(), args.device)


if __name__ == "__main__":
    main()
