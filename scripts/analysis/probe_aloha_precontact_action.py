"""Probe layer-16 features and fixed-epoch-250 ALOHA action targets pre-contact.

The CPU lock/capture stage uses only the six audited native query starts. GPU
inference is a separate, explicit, approval-gated mode; predicted actions are
never executed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "analysis" / "aloha_precontact_action_probe"
INPUTS = ROOT / "docs" / "analysis" / "aloha_full_cohort"
STUDY, PLAN = "aloha_progression_250_v1", "415a08a2c6f2"
MODELS = {"GR00T": ("exp05", "groot", "groot_n17_3b"),
          "Qwen": ("exp06", "qwen3vl", "qwen3_vl_2b")}
SEEDS = (3, 4, 5)
HORIZON, DISPATCH = 16, 8
NOISE_SEED = 20261126
TASK_TEXT = "Pick up the cube with the right arm and transfer it to the left arm."


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_array(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(value)
    header = json.dumps((arr.shape, arr.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + arr.tobytes()).hexdigest()


def hash_torch_tensor(value, torch) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps((tuple(tensor.shape), str(tensor.dtype)),
                        separators=(",", ":")).encode()
    raw = tensor.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header + raw).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def map_aloha_action_to_qpos(sim_qpos: np.ndarray, action_target: np.ndarray,
                              unnormalize_gripper,
                              actuator_ctrlrange: np.ndarray | None = None) -> np.ndarray:
    """Apply Gym-Aloha's 14-D absolute target ordering to MuJoCo qpos slots."""
    qpos = np.asarray(sim_qpos, dtype=np.float64).copy()
    target = np.asarray(action_target, dtype=np.float64)
    if qpos.ndim != 1 or len(qpos) < 16 or target.shape != (14,):
        raise ValueError(f"Expected MuJoCo qpos >=16 and ALOHA target (14,), got {qpos.shape}/{target.shape}")
    qpos[:6] = target[:6]
    qpos[6] = unnormalize_gripper(float(target[6]))
    qpos[7] = -qpos[6]
    qpos[8:14] = target[7:13]
    qpos[14] = unnormalize_gripper(float(target[13]))
    qpos[15] = -qpos[14]
    if actuator_ctrlrange is not None:
        limits = np.asarray(actuator_ctrlrange, dtype=np.float64)
        if limits.shape != (16, 2) or not np.isfinite(limits).all():
            raise ValueError(f"Expected finite ALOHA actuator ctrlrange (16, 2), got {limits.shape}")
        qpos[:16] = np.clip(qpos[:16], limits[:, 0], limits[:, 1])
    return qpos


def state_from_aloha_qpos(sim_qpos: np.ndarray, normalize_gripper) -> np.ndarray:
    qpos = np.asarray(sim_qpos, dtype=np.float64)
    if qpos.ndim != 1 or len(qpos) < 16:
        raise ValueError(f"Expected MuJoCo qpos >=16, got {qpos.shape}")
    return np.concatenate((qpos[:6], [normalize_gripper(qpos[6])], qpos[8:14],
                           [normalize_gripper(qpos[14])])).astype(np.float32)


def noise_for_observations(observation_ids: list[str]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(NOISE_SEED)
    return {f"noise_{oid}": rng.standard_normal((HORIZON, 14)).astype(np.float32)
            for oid in observation_ids}


def verify_production_fk(snapshots: dict[str, np.ndarray], observation_meta: dict) -> dict:
    """CPU-only check of action->ctrl/qpos mapping and query-state clearance."""
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import gymnasium as gym
    import gym_aloha
    import mujoco
    from gym_aloha.constants import (normalize_puppet_gripper_position,
                                     unnormalize_puppet_gripper_position)
    from scripts.analysis.analyze_aloha_r4_failures import clearance_cm

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    physics, task = env.unwrapped._env.physics, env.unwrapped._env.task
    model = physics.model.copy().ptr
    data = mujoco.MjData(model)
    joint_transmission = int(mujoco.mjtTrn.mjTRN_JOINT)
    if (model.nu != 16 or not np.all(model.actuator_trntype == joint_transmission)
            or not np.array_equal(
                model.jnt_qposadr[model.actuator_trnid[:, 0]], np.arange(16))):
        raise ValueError("Aloha FK assumes the 16 direct joint actuators match qpos slots 0:16")
    actuator_ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=np.float64).copy()
    cube_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_box"))
    donor_geom = int(mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "vx300s_right/10_right_gripper_finger"))
    distmax_m = 2.0
    model_disableflags = int(model.opt.disableflags)
    nativeccd_mask = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    baselines = {}
    try:
        if model.nq != len(next(v for k, v in snapshots.items() if k.endswith("_sim_qpos"))):
            raise ValueError("Captured MuJoCo qpos width differs from installed ALOHA model")
        for obs_id, meta in observation_meta.items():
            qpos = snapshots[f"{obs_id}_sim_qpos"].astype(np.float64)
            state = snapshots[f"{obs_id}_state"].astype(np.float64)
            reconstructed = state_from_aloha_qpos(qpos, normalize_puppet_gripper_position)
            if not np.allclose(reconstructed, state, atol=1e-6, rtol=0):
                raise ValueError(f"Captured qpos/state mapping mismatch: {obs_id}")

            # The agent's action order must map to the same actuator targets used
            # by BimanualViperXTask.before_step; no time integration is involved.
            left_gripper = float(unnormalize_puppet_gripper_position(state[6]))
            right_gripper = float(unnormalize_puppet_gripper_position(state[13]))
            expected_ctrl = np.concatenate((state[:6], [left_gripper, -left_gripper],
                                            state[7:13], [right_gripper, -right_gripper]))
            old_ctrl = physics.data.ctrl.copy()
            try:
                task.before_step(state.astype(np.float32), physics)
                if not np.allclose(physics.data.ctrl, expected_ctrl, atol=1e-7, rtol=0):
                    raise ValueError(f"Gym-Aloha before_step command mapping mismatch: {obs_id}")
                expected_target_qpos = map_aloha_action_to_qpos(
                    qpos, state, unnormalize_puppet_gripper_position, actuator_ctrlrange)
                if not np.allclose(expected_target_qpos[:16],
                                   np.clip(physics.data.ctrl, actuator_ctrlrange[:, 0],
                                           actuator_ctrlrange[:, 1]), atol=1e-7, rtol=0):
                    raise ValueError(f"Action-target FK mapping differs from actuator controls: {obs_id}")
            finally:
                physics.data.ctrl[:] = old_ctrl

            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            fromto = np.zeros(6, dtype=np.float64)
            distance_m = float(mujoco.mj_geomDistance(
                model, data, cube_geom, donor_geom, distmax_m, fromto))
            clearance = clearance_cm(distance_m, fromto, distmax_m)
            baselines[obs_id] = {
                "query_cube_to_donor_finger_clearance_cm": float(clearance),
                "nativeccd_enabled": not bool(model_disableflags & nativeccd_mask),
                "mujoco_model_disableflags": model_disableflags,
                "actuator_ctrlrange_sha256": hash_array(actuator_ctrlrange),
                "cube_geom": "red_box", "donor_finger_geom": "vx300s_right/10_right_gripper_finger",
            }
            meta.update(baselines[obs_id])
    finally:
        env.close()
    return baselines


def validate_contact_inputs() -> tuple[list[dict[str, str]], dict[str, np.ndarray], dict[str, dict]]:
    selection_path = INPUTS / "next_probe_selection.csv"
    verification_path = INPUTS / "probe_contact_verification.csv"
    gate_manifest_path = INPUTS / "probe_contact_verification_manifest.json"
    with selection_path.open(newline="", encoding="utf-8") as stream:
        selected = list(csv.DictReader(stream))
    with verification_path.open(newline="", encoding="utf-8") as stream:
        verified = list(csv.DictReader(stream))
    gate_manifest = json.loads(gate_manifest_path.read_text(encoding="utf-8"))
    if (len(selected) != 6 or len(verified) != 12
            or int(gate_manifest.get("strict_precontact_candidates", 0)) != 6):
        raise ValueError("The six-case saved-action contact gate is not complete")
    if any(str(r["strict_precontact_query"]).lower() != "true"
           or str(r["saved_state_reward_contact_prefix_parity"]).lower() != "true"
           for r in verified):
        raise ValueError("A selected query input failed strict pre-contact or replay parity")
    verification_by_key = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                           for r in verified}
    if len(verification_by_key) != 12:
        raise ValueError("Duplicate query path in contact verification")
    archive_path = INPUTS / "probe_query_observations.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        snapshots = {name: np.asarray(archive[name]).copy() for name in archive.files}
    observation_meta = {}
    for candidate in selected:
        seed, start = int(candidate["training_seed"]), int(candidate["initial_state_id"])
        for model in MODELS:
            key = f"s{seed}_start{start}_{model}"
            image, state, sim_qpos = (snapshots[f"{key}_image"], snapshots[f"{key}_state"],
                                      snapshots[f"{key}_sim_qpos"])
            gate_row = verification_by_key[(seed, start, model)]
            image_hash = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
            if image_hash != gate_row["query_top_image_sha256"]:
                raise ValueError(f"Captured query image hash mismatch: {key}")
            observation_meta[key] = {
                "observation_id": key, "training_seed": seed, "initial_state_id": start,
                "source_backbone_path": model,
                "winner_direction": candidate["winner_direction"],
                "query_action_step_1based": int(candidate[
                    "query_action_step_before_first_paired_reward_1_or_2"]),
                "source_image_sha256": image_hash,
                "raw_state_sha256": hash_array(state),
                "sim_qpos_sha256": hash_array(sim_qpos),
                "source_reward_first_r1_or_r2_step": gate_row["source_reward_first_r1_or_r2_step"],
                "source_first_donor_contact_action_step": gate_row[
                    "source_first_donor_contact_action_step"],
                "source_first_receiver_contact_action_step": gate_row[
                    "source_first_receiver_contact_action_step"],
            }
    return selected, snapshots, observation_meta


def checkpoint_configs() -> tuple[dict, dict, dict, dict]:
    sys.path.insert(0, str(ROOT))
    import torch
    from configs.registry import get_config
    from experiment_protocol import checkpoint_config
    from scripts.analysis.run_aloha_equal_pickup_time import record_and_trace
    from scripts.analysis.probe_aloha_matched_action import head_inference_signature

    configs, checkpoints, records = {}, {}, {}
    provenance_by_model = {}
    live_encoder_verified = set()
    for seed in SEEDS:
        for model, (exp, _, _) in MODELS.items():
            record, checkpoint_path, trace_path = record_and_trace(seed, exp)
            if int(record["checkpoint_epoch"]) != 250 or record.get("study_id") != STUDY:
                raise ValueError(f"Expected fixed epoch-250 final-test head: {model}/seed{seed}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                    verify_live_encoder=False)
            provenance = checkpoint.get("encoder_provenance", {})
            pair = (provenance.get("encoder_code_id"), provenance.get("source_assets"))
            if model in provenance_by_model and provenance_by_model[model] != pair:
                raise ValueError(f"Encoder provenance differs across {model} seed checkpoints")
            provenance_by_model[model] = pair
            if model not in live_encoder_verified:
                cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                        verify_live_encoder=True)
                live_encoder_verified.add(model)
            if (cfg.use_relative_actions is not False or cfg.action_dim != 14
                    or cfg.state_dim != 14 or cfg.action_horizon != HORIZON
                    or cfg.inference_horizon != DISPATCH or tuple(cfg.vlm_extract_layers) != (16,)
                    or cfg.task_text != TASK_TEXT):
                raise ValueError(f"Unexpected ALOHA action/query config: {model}/seed{seed}")
            key = (model, seed)
            configs[key] = cfg
            checkpoints[key] = checkpoint_path
            records[key] = (record, trace_path)
    signatures = {key: head_inference_signature(cfg) for key, cfg in configs.items()}
    reference = next(iter(signatures.values()))
    for key, signature in signatures.items():
        if signature != reference:
            raise ValueError(f"Matched head config mismatch at {key}")
    return configs, checkpoints, records, provenance_by_model


def input_inventory(selected, snapshots, observation_meta, configs, checkpoints, records,
                    provenance_by_model) -> dict:
    inputs = {}

    def add(path: Path) -> None:
        path = path.resolve()
        try:
            label = path.relative_to(ROOT).as_posix()
        except ValueError:
            label = f"external:{path.as_posix()}"
        inputs[label] = {"size_bytes": path.stat().st_size, "sha256": sha256(path)}

    source_files = [
        Path(__file__).resolve(),
        ROOT / "scripts/analysis/probe_aloha_matched_action.py",
        ROOT / "scripts/analysis/probe_aloha_precontact_action_overlay.py",
        ROOT / "scripts/analysis/analyze_aloha_full_cohort.py",
        ROOT / "scripts/analysis/verify_aloha_probe_contact_gate.py",
        ROOT / "scripts/analysis/analyze_aloha_r4_failures.py",
        ROOT / "scripts/analysis/run_aloha_equal_pickup_time.py",
        ROOT / "models/vla.py", ROOT / "models/vla_train.py", ROOT / "models/flow_matching.py",
        ROOT / "models/backbones.py", ROOT / "models/vision_patch_projection.py",
        ROOT / "data/aloha/dataset.py", ROOT / "envs/aloha_env.py",
        ROOT / "experiment_protocol.py", ROOT / "configs/registry.py",
        ROOT / "configs/base_config.py", ROOT / "configs/aloha/exp01_baseline.py",
        ROOT / "configs/aloha/exp05_groot_transfer.py", ROOT / "configs/aloha/exp06_qwen3vl_transfer.py",
    ]
    source_files.extend(path for path in INPUTS.iterdir()
                        if path.is_file() and path.suffix in (".csv", ".json", ".npz", ".md", ".png"))
    for path in source_files:
        add(path)
    gate_manifest = json.loads((INPUTS / "probe_contact_verification_manifest.json")
                               .read_text(encoding="utf-8"))
    for raw_path, expected in gate_manifest["input_hashes_sha256"].items():
        path = Path(raw_path) if raw_path.startswith("C:/") else ROOT / raw_path
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Contact-gate source changed: {raw_path}")
        label = (f"external:{path.as_posix()}" if ROOT not in path.parents
                 else path.relative_to(ROOT).as_posix())
        inputs[label] = {"size_bytes": path.stat().st_size, "sha256": expected}
    model_dirs = {"groot_n17_3b", "cosmos_reason2_2b", "qwen3_vl_2b"}
    for directory in model_dirs:
        model_dir = ROOT / "asset/models" / directory
        if not model_dir.is_dir():
            raise FileNotFoundError(model_dir)
        for path in model_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() != ".safetensors":
                add(path)
    for model, (_, source_assets) in provenance_by_model.items():
        for relpath, expected in source_assets.items():
            path = ROOT / relpath
            if not path.is_file() or sha256(path) != expected:
                raise ValueError(f"Checkpoint encoder asset changed: {relpath}")
            inputs[relpath] = {"size_bytes": path.stat().st_size, "sha256": expected}
    for key, checkpoint in checkpoints.items():
        add(checkpoint)
        result, trace = records[key]
        result_path = (ROOT / "asset/durable/aloha/evaluation_results" / STUDY / PLAN
                       / "aloha" / MODELS[key[0]][0] / f"seed_{key[1]:03d}" / "final_test.json")
        add(result_path)
        add(trace)
    overlay_root = Path(os.environ.get(
        "ACTION_OMNI_HF_OVERLAY_ROOT",
        r"C:\Users\SK\miniconda3\envs\vla_libero\Lib\site-packages")).resolve()
    overlay_source_count = 0
    for package in ("transformers", "huggingface_hub"):
        package_root = overlay_root / package
        if not package_root.is_dir():
            raise FileNotFoundError(f"Expected existing HF overlay package: {package_root}")
        for path in package_root.rglob("*.py"):
            add(path)
            overlay_source_count += 1
    return inputs, overlay_root, overlay_source_count


def lock_cpu_protocol() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from scripts.analysis.probe_aloha_matched_action import head_inference_signature
    selected, snapshots, observation_meta = validate_contact_inputs()
    configs, checkpoints, records, provenance_by_model = checkpoint_configs()
    fk_baselines = verify_production_fk(snapshots, observation_meta)
    state_normalization = np.asarray([configs[("GR00T", SEEDS[0])].state_mean,
                                      configs[("GR00T", SEEDS[0])].state_std], dtype=np.float64)
    action_denormalization = np.asarray([configs[("GR00T", SEEDS[0])].action_mean,
                                         configs[("GR00T", SEEDS[0])].action_std], dtype=np.float64)
    from data.aloha.dataset import resize_frame
    for obs_id, meta in observation_meta.items():
        state = snapshots[f"{obs_id}_state"].astype(np.float64)
        qpos = snapshots[f"{obs_id}_sim_qpos"].astype(np.float64)
        from gym_aloha.constants import normalize_puppet_gripper_position
        reconstructed = state_from_aloha_qpos(qpos, normalize_puppet_gripper_position)
        if not np.allclose(reconstructed, state, atol=1e-6, rtol=0):
            raise ValueError(f"14-D policy state does not match full MuJoCo qpos: {obs_id}")
        meta["normalized_state_sha256"] = hash_array(
            ((state - np.asarray(configs[("GR00T", meta["training_seed"])].state_mean))
             / (np.asarray(configs[("GR00T", meta["training_seed"])].state_std) + 1e-8)).astype(np.float32))
        meta["resized_image_sha256"] = hash_array(np.asarray(
            resize_frame(snapshots[f"{obs_id}_image"],
                         configs[("GR00T", meta["training_seed"])].aloha_img_w,
                         configs[("GR00T", meta["training_seed"])].aloha_img_h), dtype=np.uint8))
    observation_ids = sorted(observation_meta)
    noises = noise_for_observations(observation_ids)
    noise_path = OUT / "flow_noise.npz"
    np.savez_compressed(noise_path, **noises)
    inputs, overlay_root, overlay_source_count = input_inventory(
        selected, snapshots, observation_meta, configs, checkpoints, records, provenance_by_model)
    inputs[noise_path.relative_to(ROOT).as_posix()] = {
        "size_bytes": noise_path.stat().st_size, "sha256": sha256(noise_path)}
    checkpoint_info = {}
    for key, path in checkpoints.items():
        checkpoint_info[f"{key[0]}_seed_{key[1]}"] = {
            "path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "epoch": 250}
    signatures = {f"{model}_seed_{seed}": head_inference_signature(configs[(model, seed)])
                  for model in MODELS for seed in SEEDS}
    lock = {
        "schema": 1,
        "purpose": "Outcome-conditioned, same-input pre-donor-contact layer-16/head probe; prediction only.",
        "selection_rule": "Lowest reset ID by seed and R4 winner direction in the S10-only/R4-only stratum; both source prefixes strict pre-contact and replay-verified.",
        "selection": selected, "observation_ids": observation_ids,
        "observations": observation_meta,
        "training_seeds": list(SEEDS), "checkpoint_epoch": 250,
        "checkpoints": checkpoint_info,
        "head_config_signatures": signatures,
        "all_six_head_configs_match": True,
        "same_state_normalization_sha256": hash_array(state_normalization),
        "same_action_denormalization_sha256": hash_array(action_denormalization),
        "production_action_to_fk_check": "passed for all 12 query inputs; 14-D task targets match Gym-Aloha before_step actuator control and MuJoCo state mapping",
        "query_geometric_baselines": fk_baselines,
        "action_semantics": {
            "representation": "absolute joint targets; no relative-action integration",
            "dimension_order": "left arm joints 0-5, left normalized gripper 6, right arm joints 7-12, right normalized gripper 13",
            "chunk": HORIZON, "native_dispatch_prefix": DISPATCH,
            "target_fk": "map 14-D absolute targets through Gym-Aloha gripper unnormalization, clip the 16 direct joint controls to loaded actuator ctrlrange, set matching joint qpos while retaining captured cube freejoint, then mj_forward and measure cube-to-reward-finger clearance",
            "primary_metric_locked_before_prediction": "minimum right-finger/cube surface clearance across the first 8 predicted absolute target postures after production actuator control limits, and reduction from current query clearance; descriptive kinematic proxy only",
            "gripper": "report target dimension 13 in configured normalized units separately; do not infer grasp or closure from target alone",
        },
        "decoder_inputs": {
            "global_condition": "512-D adapter context concatenated with 14-D normalized robot state",
            "cross_attention": "96x512 adapter token sequence, split into valid input tokens and canonical padding for comparison",
        },
        "noise": {"generator": "NumPy PCG64", "seed": NOISE_SEED,
                  "shape_per_observation": [HORIZON, 14], "paired_across_backbones": True,
                  "tensor_sha256": {key: hash_array(value) for key, value in noises.items()}},
        "inference_run": False, "gpu_slot_approved": False,
        "transformers_overlay": {"source_root": overlay_root.as_posix(),
                                  "transformers_version": "4.57.6",
                                  "huggingface_hub_version": "0.36.0",
                                  "python_source_file_count": overlay_source_count,
                                  "launcher_sha256": sha256(
                                      ROOT / "scripts/analysis/probe_aloha_precontact_action_overlay.py")},
        "inputs_sha256": inputs,
        "script_sha256": sha256(Path(__file__).resolve()),
    }
    lock_path = OUT / "protocol_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    report = [
        "# ALOHA pre-contact VLM/action-head probe protocol", "",
        "## Status", "",
        "The sample, replayed input snapshots, checkpoint weights, inference configuration, and initial flow-noise tensors are locked. Model inference has not run. No predicted action is executed.",
        "",
        "## Question and sample", "",
        "For the same pre-contact image, instruction, and robot state, do GR00T and Qwen produce different layer-16 features, and how do their separately trained token adapters and action decoders turn those inputs into different action targets?",
        "",
        "This is an outcome-conditioned diagnostic sample, not a benchmark estimate. It contains the lowest reset ID per training seed and R4 winner direction among the GR00T-only-S10/GR00T-only-R4 or Qwen-only-S10/Qwen-only-R4 strata. Each reset contributes two source-policy observations; the two source paths are different states, while each captured image/state is cross-evaluated by both backbones and both same-seed native heads.",
        "",
        "The contact gate replayed each saved-action prefix and verified no donor or receiver cube contact before or at the query observation in all 12 path-specific inputs. Each query is the native 8-action replanning boundary immediately before the first donor-cube contact in the saved path. Query action steps are: " + ", ".join(f"seed {row['training_seed']} {row['winner_direction']} start {row['initial_state_id']} → {row['query_action_step_before_first_paired_reward_1_or_2']}" for row in selected) + ".",
        "",
        "## Frozen measurement", "",
        "Primary action measure is the minimum geometric clearance from the fixed cube pose to the right/donor finger geoms across the first 8 predicted absolute target postures. Each target is mapped using Gym-Aloha's production joint order and `unnormalize_puppet_gripper_position`, then evaluated with MuJoCo forward kinematics. The query state's clearance is the reference. This measures the geometry of commanded targets; it is not executed motion, force, grasp, or a success label. The 16-step output is retained, but only actions 1–8 are treated as the configured dispatch prefix. Gripper targets are reported separately from arm-joint radians.",
        "",
        "For each exact input, both trained heads receive the same explicit saved 16×14 initial-noise tensor. The file stores the actual float32 tensor to be converted to the matched model condition dtype; both cross-backbone calls reuse the same per-input array. This single draw is exploratory. The decoder uses both global context-plus-state conditioning and per-token adapter cross-attention. The GR00T and Qwen adapters/decoders are separately trained, so a downstream difference cannot be attributed to the frozen feature transformation alone.",
        "During inference, hashes are recorded for every tensor produced by each native model processor, as well as the source image, state, normalized state, layer-16 outputs, adapted tokens, decoder conditions, initial noise, and predictions. Model-specific processor tensors may differ even though the captured source image and instruction are identical.",
        "",
        "## Reproduction", "",
        "CPU lock/noise preparation: `conda run -n vla python scripts/analysis/probe_aloha_precontact_action.py --lock-only`. Validate the existing Transformer overlay without loading weights on GPU: `conda run -n vla python scripts/analysis/probe_aloha_precontact_action_overlay.py --check-only`. Inference remains gated until the parent approves a GPU slot and passes `--gpu-slot-approved` explicitly.",
        "",
        "See `protocol_lock.json` for all selected IDs, query identities, checkpoint hashes, processor/config hashes, head-config parity, and noise hashes. The full-cohort accounting is in `../aloha_full_cohort/report.md`.",
    ]
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Locked {len(observation_ids)} inputs / {len(checkpoint_info)} epoch-250 heads; inference not run")


def locked_inputs_for_inference():
    lock_path = OUT / "protocol_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Run --lock-only and review protocol_lock.json first")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["script_sha256"] != sha256(Path(__file__).resolve()):
        raise ValueError("Probe source changed after locking; rerun --lock-only")
    for raw_path, item in lock["inputs_sha256"].items():
        path = Path(raw_path.removeprefix("external:")) if raw_path.startswith("external:") else ROOT / raw_path
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Locked probe input changed: {raw_path}")
    selected, snapshots, observation_meta = validate_contact_inputs()
    if len(observation_meta) != 12 or sorted(observation_meta) != lock["observation_ids"]:
        raise ValueError("Current saved observations differ from the CPU protocol lock")
    if set(lock["observations"]) != set(observation_meta):
        raise ValueError("Locked observation metadata differs from the saved input set")
    for obs_id, meta in observation_meta.items():
        locked_meta = lock["observations"][obs_id]
        for field in ("source_image_sha256", "raw_state_sha256", "sim_qpos_sha256"):
            if meta[field] != locked_meta[field]:
                raise ValueError(f"Locked observation {field} changed: {obs_id}")
        meta.update(locked_meta)
    if len(lock["checkpoints"]) != 6 or lock["all_six_head_configs_match"] is not True:
        raise ValueError("Incomplete/mismatched fixed-epoch head lock")
    with np.load(OUT / "flow_noise.npz", allow_pickle=False) as archive:
        noises = {key.removeprefix("noise_"): np.asarray(archive[key]).copy()
                  for key in archive.files}
    if set(noises) != set(observation_meta):
        raise ValueError("Locked paired-noise input set differs from observations")
    for key, noise in noises.items():
        if hash_array(noise) != lock["noise"]["tensor_sha256"][f"noise_{key}"]:
            raise ValueError(f"Initial noise differs from lock: {key}")
    return lock, selected, snapshots, observation_meta, noises


def encode_layer16_features(configs: dict, snapshots: dict[str, np.ndarray],
                            observation_meta: dict, device, torch):
    from PIL import Image
    from data.aloha.dataset import resize_frame
    from models.vla import VLAModel
    from scripts.analysis.probe_aloha_matched_action import feature_metrics

    features, raw_arrays, feature_rows = {}, {}, []
    for backbone, (exp, _, _) in MODELS.items():
        cfg = configs[(backbone, SEEDS[0])]
        cfg.device = "cuda"
        model = VLAModel(cfg)
        model.vlm.to(device).eval()
        for obs_id in sorted(observation_meta):
            meta = observation_meta[obs_id]
            source = snapshots[f"{obs_id}_image"]
            image = resize_frame(source, cfg.aloha_img_w, cfg.aloha_img_h)
            resized = np.asarray(image, dtype=np.uint8)
            if hash_array(resized) != meta["resized_image_sha256"]:
                raise ValueError(f"Training/eval image resize mismatch: {obs_id}")
            inputs = model.build_vlm_inputs([image], [cfg.task_text], device)
            input_ids = inputs["input_ids"].detach().cpu().numpy()[0]
            processor_input_hashes = {
                key: hash_torch_tensor(value, torch)
                for key, value in inputs.items() if torch.is_tensor(value)
            }
            attention = inputs.get("attention_mask")
            valid = (np.ones(len(input_ids), dtype=bool) if attention is None else
                     attention.detach().cpu().numpy()[0].astype(bool))
            grid = inputs.get("image_grid_thw")
            grid_values = ([] if grid is None else
                           grid.detach().cpu().numpy().reshape(-1).tolist())
            with torch.inference_mode():
                tokens, image_mask = model.encode_vlm(inputs)
            tokens = tokens.detach().float().cpu().numpy()[0]
            image_mask = image_mask.detach().cpu().numpy()[0].astype(bool)
            if tokens.ndim != 2 or tokens.shape[1] != 2048 or len(tokens) != len(image_mask):
                raise ValueError(f"Unexpected layer-16 feature shape: {obs_id}/{backbone}/{tokens.shape}")
            if len(valid) > len(tokens):
                raise ValueError(f"Processor tokens exceed padded feature sequence: {obs_id}/{backbone}")
            valid_mask = np.zeros(len(tokens), dtype=bool)
            valid_mask[:len(valid)] = valid
            if np.any(image_mask & ~valid_mask):
                raise ValueError(f"Image mask marks padded tokens valid: {obs_id}/{backbone}")
            feature = {
                "tokens": tokens, "image_mask": image_mask, "valid_mask": valid_mask,
                "input_ids": input_ids, "attention_mask": valid.astype(np.uint8),
                "grid": grid_values, "processor_input_hashes": processor_input_hashes,
            }
            features[(obs_id, backbone)] = feature
            for suffix, value in (("tokens", tokens), ("image_mask", image_mask.astype(np.uint8)),
                                  ("valid_mask", valid_mask.astype(np.uint8)),
                                  ("input_ids", input_ids),
                                  ("attention_mask", valid.astype(np.uint8))):
                raw_arrays[f"{suffix}_{obs_id}_{backbone}"] = value

        del model
        torch.cuda.empty_cache()

    for obs_id, meta in observation_meta.items():
        groot, qwen = features[(obs_id, "GR00T")], features[(obs_id, "Qwen")]
        g_img = groot["tokens"][groot["image_mask"] & groot["valid_mask"]]
        q_img = qwen["tokens"][qwen["image_mask"] & qwen["valid_mask"]]
        g_txt = groot["tokens"][groot["valid_mask"] & ~groot["image_mask"]]
        q_txt = qwen["tokens"][qwen["valid_mask"] & ~qwen["image_mask"]]
        same_grid = groot["grid"] == qwen["grid"] and g_img.shape == q_img.shape
        img_a, img_b = ((g_img, q_img) if same_grid else (g_img.mean(0), q_img.mean(0)))
        txt_a, txt_b = g_txt.mean(0), q_txt.mean(0)
        image_metrics, text_metrics = feature_metrics(img_a, img_b), feature_metrics(txt_a, txt_b)
        feature_rows.append({
            "observation_id": obs_id, "training_seed": meta["training_seed"],
            "initial_state_id": meta["initial_state_id"],
            "winner_direction": meta["winner_direction"],
            "source_backbone_path": meta["source_backbone_path"],
            "same_image_bytes": True,
            "same_instruction": True,
            "groot_image_tokens_valid": len(g_img), "qwen_image_tokens_valid": len(q_img),
            "groot_nonimage_tokens_valid": len(g_txt), "qwen_nonimage_tokens_valid": len(q_txt),
            "image_grid_match": same_grid,
            "image_comparison": "same patch-index flattening" if same_grid else "valid-token mean only",
            "raw_image_cosine": image_metrics["cosine"],
            "raw_image_mean_abs": image_metrics["mean_abs"],
            "raw_image_relative_l2": image_metrics["relative_l2"],
            "raw_nonimage_mean_cosine": text_metrics["cosine"],
            "raw_nonimage_mean_abs": text_metrics["mean_abs"],
            "raw_nonimage_relative_l2": text_metrics["relative_l2"],
            "input_ids_equal": bool(np.array_equal(groot["input_ids"], qwen["input_ids"])),
            "groot_input_ids_sha256": hash_array(groot["input_ids"]),
            "qwen_input_ids_sha256": hash_array(qwen["input_ids"]),
            "groot_feature_sha256": hash_array(groot["tokens"]),
            "qwen_feature_sha256": hash_array(qwen["tokens"]),
            "groot_processor_input_tensors_sha256": json.dumps(
                groot["processor_input_hashes"], sort_keys=True),
            "qwen_processor_input_tensors_sha256": json.dumps(
                qwen["processor_input_hashes"], sort_keys=True),
        })
    np.savez_compressed(OUT / "raw_layer16_features.npz", **raw_arrays)
    write_csv(OUT / "raw_feature_comparison.csv", feature_rows)
    return features, feature_rows


def geom_clearance_cm(mujoco, model, data, cube_geom: int, donor_geom: int) -> float:
    from scripts.analysis.analyze_aloha_r4_failures import clearance_cm
    endpoints = np.zeros(6, dtype=np.float64)
    max_distance = 2.0
    distance = float(mujoco.mj_geomDistance(model, data, cube_geom, donor_geom,
                                            max_distance, endpoints))
    return float(clearance_cm(distance, endpoints, max_distance))


def target_chunk_geometry(mujoco, model, data, sim_qpos: np.ndarray,
                          targets: np.ndarray, cube_geom: int, donor_geom: int,
                          unnormalize_gripper, actuator_ctrlrange: np.ndarray,
                          baseline_clearance_cm: float) -> tuple[list[dict], int]:
    rows = []
    for step, target in enumerate(np.asarray(targets)[:DISPATCH], start=1):
        raw_qpos = map_aloha_action_to_qpos(sim_qpos, target, unnormalize_gripper)
        target_qpos = map_aloha_action_to_qpos(
            sim_qpos, target, unnormalize_gripper, actuator_ctrlrange)
        clipped_dims = np.flatnonzero(~np.isclose(raw_qpos[:16], target_qpos[:16], atol=1e-7, rtol=0))
        data.qpos[:] = target_qpos
        mujoco.mj_forward(model, data)
        clearance = geom_clearance_cm(mujoco, model, data, cube_geom, donor_geom)
        rows.append({
            "dispatch_action_step": step,
            "target_cube_donor_finger_clearance_cm": clearance,
            "clearance_change_from_query_cm": clearance - baseline_clearance_cm,
            "actuator_saturated": bool(len(clipped_dims)),
            "actuator_saturated_dimensions": json.dumps(clipped_dims.tolist()),
        })
    return rows, int(np.argmin([row["target_cube_donor_finger_clearance_cm"]
                                for row in rows])) + 1


def prediction_target_geometry(pred_arrays: dict[str, np.ndarray], observation_meta: dict,
                               snapshots: dict[str, np.ndarray], mujoco, gym,
                               unnormalize_gripper) -> tuple[list[dict], dict[tuple[str, str], dict]]:
    """Evaluate predicted target postures with frozen cube pose and production limits."""
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    detail_rows, summary_by_key = [], {}
    try:
        physics = env.unwrapped._env.physics
        model = physics.model.copy().ptr
        data = mujoco.MjData(model)
        if (model.nu != 16 or not np.all(model.actuator_trntype == int(mujoco.mjtTrn.mjTRN_JOINT))
                or not np.array_equal(model.jnt_qposadr[model.actuator_trnid[:, 0]], np.arange(16))):
            raise ValueError("Loaded ALOHA actuator order no longer maps directly to qpos 0:16")
        ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=np.float64).copy()
        cube_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_box"))
        donor_geom = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "vx300s_right/10_right_gripper_finger"))
        if min(cube_geom, donor_geom) < 0:
            raise ValueError("Could not find the cube or reward-relevant donor-finger geometry")

        for obs_id, meta in observation_meta.items():
            seed = int(meta["training_seed"])
            sim_qpos = snapshots[f"{obs_id}_sim_qpos"].astype(np.float64)
            baseline = float(meta["query_cube_to_donor_finger_clearance_cm"])
            for backbone in MODELS:
                name = f"{obs_id}_{backbone}_s{seed}"
                targets = pred_arrays[f"target_{name}"]
                steps, min_step = target_chunk_geometry(
                    mujoco, model, data, sim_qpos, targets, cube_geom, donor_geom,
                    unnormalize_gripper, ctrlrange, baseline)
                for row in steps:
                    detail_rows.append({
                        "observation_id": obs_id, "training_seed": seed,
                        "initial_state_id": meta["initial_state_id"],
                        "winner_direction": meta["winner_direction"], "backbone": backbone,
                        **row,
                    })
                minimum = steps[min_step - 1]
                summary_by_key[(obs_id, backbone)] = {
                    "query_clearance_cm": baseline,
                    "minimum_target_clearance_first8_cm": minimum[
                        "target_cube_donor_finger_clearance_cm"],
                    "minimum_target_clearance_step_first8": min_step,
                    "minimum_target_clearance_change_from_query_first8_cm": minimum[
                        "clearance_change_from_query_cm"],
                    "actuator_saturated_steps_first8": sum(row["actuator_saturated"] for row in steps),
                    "actuator_saturated_dimensions_first8": sorted({
                        int(dim) for row in steps
                        for dim in json.loads(row["actuator_saturated_dimensions"])}),
                }
    finally:
        env.close()
    return detail_rows, summary_by_key


def assert_explicit_sampler_parity(decoder, cond, adapted, noise, num_steps: int,
                                   torch, explicit_sample) -> None:
    """Check our saved-noise Euler path against the decoder's native sampler."""
    native_randn = torch.randn
    expected_shape = tuple(noise.shape)

    def fixed_randn(*size, **kwargs):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        if shape != expected_shape:
            return native_randn(*size, **kwargs)
        requested_device = kwargs.get("device", noise.device)
        requested_dtype = kwargs.get("dtype", noise.dtype)
        if torch.device(requested_device) != noise.device or requested_dtype != noise.dtype:
            raise ValueError("Native sampler requested a different noise device or dtype")
        return noise.clone()

    torch.randn = fixed_randn
    try:
        with torch.inference_mode():
            native = decoder.sample(cond, num_steps, adapted)
    finally:
        torch.randn = native_randn
    with torch.inference_mode():
        explicit = explicit_sample(decoder, cond, adapted, noise, num_steps)
    if not torch.allclose(native, explicit, atol=1e-7, rtol=0):
        raise ValueError("Saved-noise explicit integration differs from the native sampler")


def run_inference() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    import huggingface_hub
    import mujoco
    import gymnasium as gym
    import gym_aloha
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("The approved inference stage requires an available CUDA GPU")
    device = torch.device("cuda")
    lock, selected, snapshots, observation_meta, noises = locked_inputs_for_inference()
    overlay = lock["transformers_overlay"]
    if Path(os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT", "")).resolve().as_posix() != overlay["source_root"]:
        raise RuntimeError("Use the locked `probe_aloha_precontact_action_overlay.py` launcher")
    if (transformers.__version__ != overlay["transformers_version"]
            or huggingface_hub.__version__ != overlay["huggingface_hub_version"]
            or torch.__version__ != "2.10.0"):
        raise RuntimeError("Transformers/Hub/Torch runtime differs from the protocol lock")

    from configs.registry import get_config
    from data.aloha.dataset import resize_frame
    from experiment_protocol import checkpoint_config
    from models.vla import VLAModel
    from models.vla_train import VLATrainModel
    from scripts.analysis.run_aloha_equal_pickup_time import record_and_trace
    from scripts.analysis.probe_aloha_matched_action import (
        explicit_sample, feature_metrics,
        head_inference_signature, target_gap_by_group,
    )
    # The reusable explicit Euler helper reads its module-level Torch binding.
    import scripts.analysis.probe_aloha_matched_action as existing_probe
    existing_probe.torch = torch

    configs, checkpoints, records = {}, {}, {}
    live_encoder_verified = set()
    for seed in SEEDS:
        for backbone, (exp, _, _) in MODELS.items():
            record, checkpoint_path, trace_path = record_and_trace(seed, exp)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                    verify_live_encoder=False)
            if backbone not in live_encoder_verified:
                cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                        verify_live_encoder=True)
                live_encoder_verified.add(backbone)
            configs[(backbone, seed)] = cfg
            checkpoints[(backbone, seed)] = (checkpoint_path, checkpoint)
            records[(backbone, seed)] = (record, trace_path)
    signature_set = {json.dumps(head_inference_signature(cfg), sort_keys=True)
                     for cfg in configs.values()}
    if len(signature_set) != 1:
        raise ValueError("Checkpoint head/config parity changed after locking")
    live_signatures = {f"{model}_seed_{seed}": head_inference_signature(configs[(model, seed)])
                       for model in MODELS for seed in SEEDS}
    if live_signatures != lock["head_config_signatures"]:
        raise ValueError("Checkpoint head/config signatures differ from the reviewed CPU lock")

    features, feature_rows = encode_layer16_features(configs, snapshots,
                                                       observation_meta, device, torch)
    raw_states = {obs_id: snapshots[f"{obs_id}_state"] for obs_id in observation_meta}
    prediction_rows, pred_arrays = [], {}
    same_noise_hashes = {}
    sampler_checked = False
    for backbone, (exp, _, _) in MODELS.items():
        for seed in SEEDS:
            cfg = configs[(backbone, seed)]
            checkpoint_path, checkpoint = checkpoints[(backbone, seed)]
            model = VLATrainModel(cfg).to(device).eval()
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            for obs_id in sorted(observation_meta):
                meta = observation_meta[obs_id]
                if int(meta["training_seed"]) != seed:
                    continue
                feature = features[(obs_id, backbone)]
                embed = torch.from_numpy(feature["tokens"]).unsqueeze(0).to(device)
                image_mask = torch.from_numpy(feature["image_mask"]).unsqueeze(0).to(
                    device=device, dtype=torch.bool)
                raw_state = raw_states[obs_id].astype(np.float32)
                state_mean, state_std = (np.asarray(cfg.state_mean, dtype=np.float32),
                                         np.asarray(cfg.state_std, dtype=np.float32))
                normalized_state = ((raw_state - state_mean) / (state_std + 1e-8)).astype(np.float32)
                state_tensor = torch.from_numpy(normalized_state).unsqueeze(0).to(device)
                with torch.inference_mode():
                    cond, adapted = model._build_cond(embed, state_tensor, image_mask)
                noise_seed = np.asarray(noises[obs_id], dtype=np.float32)
                noise = torch.from_numpy(noise_seed.copy()).unsqueeze(0).to(
                    device=device, dtype=cond.dtype)
                noise_used = noise.detach().float().cpu().numpy()[0]
                noise_hash = hash_torch_tensor(noise, torch)
                if obs_id in same_noise_hashes and same_noise_hashes[obs_id] != noise_hash:
                    raise ValueError(f"Paired decoder noise differed for {obs_id}/{backbone}")
                same_noise_hashes[obs_id] = noise_hash
                if not sampler_checked:
                    assert_explicit_sampler_parity(model.decoder, cond, adapted, noise,
                                                   cfg.num_flow_steps, torch, explicit_sample)
                    sampler_checked = True
                with torch.inference_mode():
                    normalized_output = explicit_sample(model.decoder, cond, adapted, noise,
                                                        cfg.num_flow_steps)
                normalized = normalized_output[0].detach().float().cpu().numpy()
                action_mean = np.asarray(cfg.action_mean, dtype=np.float32)
                action_std = np.asarray(cfg.action_std, dtype=np.float32)
                target = normalized * action_std + action_mean
                if normalized.shape != (HORIZON, 14) or target.shape != (HORIZON, 14):
                    raise ValueError(f"Unexpected action chunk shape for {obs_id}/{backbone}")
                name = f"{obs_id}_{backbone}_s{seed}"
                context = cond[0, :cfg.vlm_adapter_dim].detach().float().cpu().numpy()
                condition = cond[0].detach().float().cpu().numpy()
                adapted_np = adapted[0].detach().float().cpu().numpy()
                for suffix, value in (("normalized", normalized), ("target", target),
                                      ("context", context), ("condition", condition),
                                      ("adapted", adapted_np),
                                      ("normalized_state", normalized_state),
                                      ("noise", noise_used)):
                    pred_arrays[f"{suffix}_{name}"] = value
                prediction_rows.append({
                    "observation_id": obs_id, "backbone": backbone,
                    "training_seed": seed, "checkpoint_epoch": 250,
                    "checkpoint_sha256": sha256(checkpoint_path),
                    "input_image_sha256": observation_meta[obs_id]["source_image_sha256"],
                    "input_raw_state_sha256": hash_array(raw_state),
                    "input_normalized_state_sha256": hash_array(normalized_state),
                    "state_normalization_sha256": hash_array(np.asarray(
                        [cfg.state_mean, cfg.state_std], dtype=np.float64)),
                    "action_denormalization_sha256": hash_array(np.asarray(
                        [cfg.action_mean, cfg.action_std], dtype=np.float64)),
                    "flow_noise_sha256": noise_hash,
                    "flow_noise_source_sha256": hash_array(noise_seed),
                    "flow_noise_dtype_used": str(noise.dtype),
                    "global_condition_sha256": hash_array(condition),
                    "adapter_tokens_sha256": hash_array(adapted_np),
                    "normalized_prediction_sha256": hash_array(normalized),
                    "target_prediction_sha256": hash_array(target),
                    "input_ids_sha256": hash_array(feature["input_ids"]),
                    "input_mask_sha256": hash_array(feature["valid_mask"].astype(np.uint8)),
                    "prediction_shape": "16x14", "predicted_actions_executed": False,
                })
            del model
            torch.cuda.empty_cache()

    np.savez_compressed(OUT / "head_predictions.npz", **pred_arrays)
    write_csv(OUT / "head_prediction_provenance.csv", prediction_rows)
    write_csv(OUT / "raw_feature_comparison.csv", feature_rows)
    from gym_aloha.constants import unnormalize_puppet_gripper_position
    geometry_rows, geometry_by_key = prediction_target_geometry(
        pred_arrays, observation_meta, snapshots, mujoco, gym,
        unnormalize_puppet_gripper_position)
    write_csv(OUT / "target_posture_geometry.csv", geometry_rows)
    summaries, action_gap_rows = [], []
    prediction_by_key = {(r["observation_id"], r["backbone"]): r for r in prediction_rows}
    raw_feature_by_id = {r["observation_id"]: r for r in feature_rows}
    for obs_id, meta in observation_meta.items():
        seed = int(meta["training_seed"])
        g_name, q_name = f"{obs_id}_GR00T_s{seed}", f"{obs_id}_Qwen_s{seed}"
        g_target, q_target = pred_arrays[f"target_{g_name}"], pred_arrays[f"target_{q_name}"]
        g_norm, q_norm = pred_arrays[f"normalized_{g_name}"], pred_arrays[f"normalized_{q_name}"]
        g_adapted, q_adapted = pred_arrays[f"adapted_{g_name}"], pred_arrays[f"adapted_{q_name}"]
        g_context, q_context = pred_arrays[f"context_{g_name}"], pred_arrays[f"context_{q_name}"]
        g_cond, q_cond = pred_arrays[f"condition_{g_name}"], pred_arrays[f"condition_{q_name}"]
        valid = features[(obs_id, "GR00T")]["valid_mask"] & features[(obs_id, "Qwen")]["valid_mask"]
        padding = ~valid
        if len(valid) != len(g_adapted) or len(valid) != len(q_adapted):
            raise ValueError(f"Adapter token mask length mismatch for {obs_id}")
        valid_metric = feature_metrics(g_adapted[valid], q_adapted[valid])
        padding_metric = feature_metrics(g_adapted[padding], q_adapted[padding]) if padding.any() else {
            "cosine": float("nan"), "mean_abs": float("nan"), "relative_l2": float("nan")}
        context_metric = feature_metrics(g_context, q_context)
        condition_metric = feature_metrics(g_cond, q_cond)
        normalized_gap = feature_metrics(g_norm[:DISPATCH], q_norm[:DISPATCH])
        target_gap = np.mean(np.abs(g_target[:DISPATCH] - q_target[:DISPATCH]), axis=0)
        target_groups = target_gap_by_group(g_target[:DISPATCH], q_target[:DISPATCH])
        for dim, value in enumerate(target_gap):
            action_gap_rows.append({
                "observation_id": obs_id, "training_seed": seed,
                "initial_state_id": meta["initial_state_id"],
                "winner_direction": meta["winner_direction"],
                "dispatch_action_dimension": dim,
                "coordinate_type": "gripper configured unit" if dim in (6, 13) else "joint radians",
                "mean_absolute_target_gap_first8": float(value),
            })
        if (prediction_by_key[(obs_id, "GR00T")]["input_normalized_state_sha256"]
                != prediction_by_key[(obs_id, "Qwen")]["input_normalized_state_sha256"]):
            raise ValueError(f"Native heads received different normalized state: {obs_id}")
        if (prediction_by_key[(obs_id, "GR00T")]["flow_noise_sha256"]
                != prediction_by_key[(obs_id, "Qwen")]["flow_noise_sha256"]):
            raise ValueError(f"Native heads received different flow noise: {obs_id}")
        groot_geometry = geometry_by_key[(obs_id, "GR00T")]
        qwen_geometry = geometry_by_key[(obs_id, "Qwen")]
        summaries.append({
            "observation_id": obs_id, "training_seed": seed,
            "initial_state_id": meta["initial_state_id"],
            "winner_direction": meta["winner_direction"],
            "source_backbone_path": meta["source_backbone_path"],
            "raw_image_feature_cosine": raw_feature_by_id[obs_id]["raw_image_cosine"],
            "raw_image_feature_relative_l2": raw_feature_by_id[obs_id]["raw_image_relative_l2"],
            "raw_nonimage_feature_cosine": raw_feature_by_id[obs_id]["raw_nonimage_mean_cosine"],
            "valid_adapter_tokens_cosine_excluding_padding": valid_metric["cosine"],
            "valid_adapter_tokens_relative_l2_excluding_padding": valid_metric["relative_l2"],
            "padding_adapter_tokens_cosine": padding_metric["cosine"],
            "adapter_context_cosine": context_metric["cosine"],
            "global_condition_cosine_context_plus_state": condition_metric["cosine"],
            "same_raw_image": True, "same_raw_state": True,
            "same_normalized_state": prediction_by_key[(obs_id, "GR00T")][
                "input_normalized_state_sha256"] == prediction_by_key[(obs_id, "Qwen")][
                "input_normalized_state_sha256"],
            "same_flow_noise": prediction_by_key[(obs_id, "GR00T")]["flow_noise_sha256"] ==
                prediction_by_key[(obs_id, "Qwen")]["flow_noise_sha256"],
            "normalized_action_first8_relative_l2_gap": normalized_gap["relative_l2"],
            "target_mean_abs_gap_first8_arm_joint_radians": target_groups["arm_joint_radians"],
            "target_mean_abs_gap_first8_gripper_configured_units": target_groups[
                "gripper_configured_units"],
            "target_mean_abs_gap_first8_by_dimension": json.dumps(target_gap.tolist()),
            "gripper_13_mean_target_G": float(g_target[:DISPATCH, 13].mean()),
            "gripper_13_mean_target_Q": float(q_target[:DISPATCH, 13].mean()),
            "query_cube_donor_clearance_cm": groot_geometry["query_clearance_cm"],
            "groot_min_target_clearance_first8_cm": groot_geometry[
                "minimum_target_clearance_first8_cm"],
            "groot_min_target_clearance_step_first8": groot_geometry[
                "minimum_target_clearance_step_first8"],
            "groot_clearance_change_from_query_first8_cm": groot_geometry[
                "minimum_target_clearance_change_from_query_first8_cm"],
            "groot_actuator_saturated_steps_first8": groot_geometry[
                "actuator_saturated_steps_first8"],
            "groot_actuator_saturated_dimensions_first8": json.dumps(
                groot_geometry["actuator_saturated_dimensions_first8"]),
            "qwen_min_target_clearance_first8_cm": qwen_geometry[
                "minimum_target_clearance_first8_cm"],
            "qwen_min_target_clearance_step_first8": qwen_geometry[
                "minimum_target_clearance_step_first8"],
            "qwen_clearance_change_from_query_first8_cm": qwen_geometry[
                "minimum_target_clearance_change_from_query_first8_cm"],
            "qwen_actuator_saturated_steps_first8": qwen_geometry[
                "actuator_saturated_steps_first8"],
            "qwen_actuator_saturated_dimensions_first8": json.dumps(
                qwen_geometry["actuator_saturated_dimensions_first8"]),
            "predicted_actions_executed": False,
        })
    write_csv(OUT / "same_input_action_comparisons.csv", summaries)
    write_csv(OUT / "action_target_gap_by_dimension.csv", action_gap_rows)
    np.savez_compressed(OUT / "raw_layer16_features.npz", **{
        f"tokens_{obs_id}_{backbone}": features[(obs_id, backbone)]["tokens"]
        for obs_id in observation_meta for backbone in MODELS})
    save_prediction_report(lock, selected, summaries, feature_rows, prediction_rows)
    manifest = {
        "schema": 1, "protocol_lock_sha256": sha256(OUT / "protocol_lock.json"),
        "input_hashes_sha256": lock["inputs_sha256"],
        "observation_count": len(observation_meta), "head_prediction_rows": len(prediction_rows),
        "cross_backbone_comparisons": len(summaries), "predicted_actions_executed": False,
        "inference_approved_by_parent": True,
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "huggingface_hub": huggingface_hub.__version__,
                    "mujoco": mujoco.__version__, "gpu": torch.cuda.get_device_name(0)},
        "outputs_sha256": {path.relative_to(ROOT).as_posix(): sha256(path)
                           for path in sorted(OUT.rglob("*"))
                           if path.is_file() and path.name != "manifest.json"},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Completed locked same-input probe: {len(summaries)} comparisons; predicted actions not executed")


def save_prediction_report(lock, selected, summaries, feature_rows, prediction_rows) -> None:
    lines = [
        "# ALOHA pre-contact VLM/action-head probe", "",
        "## Scope", "",
        "The sample is outcome-conditioned and not a benchmark estimate. Six reset pairs (one per seed × R4 winner direction) contribute two different source-policy pre-contact states each. Each exact image/state input is evaluated by both backbone+head stacks trained with that seed. Only the first 8 predictions in each 16-action chunk are summarized as the normal dispatch prefix; no prediction is stepped.",
        "",
        "Adapters and decoders are separately trained. Comparisons from layer 16 through adapted tokens, global condition, and action targets combine backbone features with learned head weights; downstream divergence does not show that the head amplified the backbone difference.",
        "",
        "## Results", "",
        f"The query produced {len(feature_rows)} raw-feature comparisons and {len(summaries)} paired same-input action comparisons. The protocol lock records exact snapshots, checkpoint hashes, matched configuration, and each actual noise tensor hash.",
        "",
        "The raw feature table compares valid image tokens and valid non-image/text tokens. Adapter-token metrics split valid tokens from canonical padding. Global decoder conditioning is the 512-D adapter context concatenated with the normalized 14-D joint state; the 96×512 adapter token sequence also enters DiT cross-attention.",
        "Hashes cover each processor input tensor per backbone; the captured source image and instruction are shared, while preprocessing tensors may be model-specific.",
        "",
        "The primary kinematic measure is minimum reward-relevant right-finger/cube surface clearance over the first eight absolute target postures, relative to the current observation. Targets are mapped through Gym-Aloha's production 14-D action order, gripper conversion, and actuator control limits before MuJoCo forward kinematics. It is a target-only geometric proxy, not executed motion or grasp; any clipped dimensions are listed per action. Joint targets use radians; grippers use configured target coordinates and are reported separately.",
        "",
        "See `raw_feature_comparison.csv`, `same_input_action_comparisons.csv`, `action_target_gap_by_dimension.csv`, `target_posture_geometry.csv`, and `head_prediction_provenance.csv`.",
        "",
        "## Interpretation limit", "",
        "This is one flow-noise draw per input, selected starts, and only three trained seed pairs. It identifies where these two native stacks predict different outputs on the same inputs; it does not isolate a causal pretraining-stage contribution or prove that the target difference causes a closed-loop success gap.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock-only", action="store_true")
    mode.add_argument("--run-inference", action="store_true")
    parser.add_argument("--gpu-slot-approved", action="store_true")
    args = parser.parse_args()
    if args.run_inference:
        if not args.gpu_slot_approved:
            raise RuntimeError("GPU inference is blocked until the parent explicitly approves a GPU slot.")
        run_inference()
        return
    lock_cpu_protocol()


if __name__ == "__main__":
    main()
