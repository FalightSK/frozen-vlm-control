"""Replay ALOHA temporal feature-patch actions and measure fresh sustained pickup.

The first eight actions come from saved offline native/patch queries. Each
branch then replans the same source policy from its actual new observation.
No policy training is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

INPUT_DIR = ROOT / "tmp/aloha_temporal_feature_patch"
INFERENCE_DIR = INPUT_DIR / "inference"
DEFAULT_OUTPUT = INPUT_DIR / "branches"
SELECTION = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/selection/selected_40.csv"
MODEL_KEYS = {"GR00T": "groot", "Qwen": "qwen3vl"}
CONDITIONS = {
    "native": "pre_native",
    "roi_contact": "pre_roi_contact",
    "background_contact": "pre_background_contact",
}
S10_STEPS = 10
ACTION_TOLERANCE = 1e-4
STATE_TOLERANCE = 1e-6


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps((array.shape, array.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_trace(row: dict[str, str]) -> dict[str, np.ndarray]:
    path = ROOT / row["source_trace_path"]
    if not path.is_file() or sha_file(path) != row["source_trace_sha256"]:
        raise ValueError(f"Saved trajectory hash mismatch: {row['case_id']}")
    with np.load(path, allow_pickle=False) as archive:
        initial_ids = archive["initial_state_ids"].tolist()
        state_id = int(row["initial_state_id"])
        if initial_ids.count(state_id) != 1:
            raise ValueError(f"Saved trajectory start is not unique: {row['case_id']}")
        index = initial_ids.index(state_id)
        trace = {name: archive[f"ep{index:04d}_{name}"].copy()
                 for name in ("state", "next_state", "action", "reward")}
    if not all(len(trace[key]) == len(trace["action"]) for key in ("state", "next_state", "reward")):
        raise ValueError(f"Saved trajectory arrays have different lengths: {row['case_id']}")
    if not np.isfinite(trace["action"]).all():
        raise ValueError(f"Saved trajectory has nonfinite actions: {row['case_id']}")
    return trace


def load_selection_labels() -> dict[tuple[int, int], dict[str, str]]:
    labels = {}
    for row in read_csv(SELECTION):
        labels[int(row["training_seed"]), int(row["initial_state_id"])] = row
    if len(labels) != 40:
        raise ValueError("Expected the locked 40-start selection file")
    return labels


def source_s10_at_400(selection_row: dict[str, str], model: str) -> tuple[bool, int | None]:
    prefix = "groot" if model == "GR00T" else "qwen"
    action_text = selection_row[f"{prefix}_s10_action_by560"]
    status = selection_row[f"{prefix}_s10_trace_status"]
    action = int(action_text) if action_text else None
    return bool(action is not None and action <= 400 and status == "in_saved_trace"), action


def replay_to_dispatch(env, row: dict[str, str], trace: dict[str, np.ndarray], arrays: dict[str, np.ndarray]):
    from scripts.analysis import aloha_same_state_branches as sim

    obs, _ = env.reset(seed=int(row["environment_seed"]))
    physics = env.unwrapped._env.physics
    if sim._mujoco_state_sha256(physics.data) != row["source_reset_state_sha256"]:
        raise RuntimeError(f"Original reset state hash differs: {row['case_id']}")
    if sim._observation_image_sha256(obs["pixels"]["top"]) != row["source_initial_image_sha256"]:
        raise RuntimeError(f"Original reset image hash differs: {row['case_id']}")

    pre_count = int(row["pre_action_count"])
    for index in range(pre_count):
        if not np.allclose(np.asarray(obs["agent_pos"], np.float32), trace["state"][index],
                           atol=STATE_TOLERANCE, rtol=0):
            raise RuntimeError(f"Saved pre-action state mismatch at {index + 1}: {row['case_id']}")
        obs, reward, terminated, truncated, _ = env.step(trace["action"][index].astype(np.float32))
        if int(reward) != int(trace["reward"][index]) or not np.allclose(
                np.asarray(obs["agent_pos"], np.float32), trace["next_state"][index],
                atol=STATE_TOLERANCE, rtol=0):
            raise RuntimeError(f"Saved prefix action/state/reward mismatch at {index + 1}: {row['case_id']}")
        if terminated or truncated:
            raise RuntimeError(f"Source terminated before the selected pre-contact dispatch: {row['case_id']}")

    image = np.asarray(obs["pixels"]["top"], dtype=np.uint8)
    state = np.asarray(obs["agent_pos"], dtype=np.float32)
    checks = (
        (array_sha(image), row["pre_image_array_sha256"], "pre image"),
        (array_sha(state), row["pre_state_sha256"], "pre robot state"),
        (sim._mujoco_state_sha256(physics.data), row["pre_integration_state_sha256"],
         "pre integration state"),
    )
    for actual, expected, label in checks:
        if actual != expected:
            raise RuntimeError(f"Replayed {label} differs from locked input: {row['case_id']}")
    saved_prefix = arrays[row["pre_saved_executed_actions8_key"]]
    if not np.array_equal(saved_prefix, trace["action"][pre_count:pre_count + 8]):
        raise RuntimeError(f"Saved first eight actions differ from trajectory: {row['case_id']}")
    return obs, sim.integration_state(physics.model, physics.data), image, state


def query_policy(obs, chunk_index: int, row: dict[str, str], vlm, head, cfg, native, torch):
    from PIL import Image
    from data.aloha import resize_frame

    raw_image = np.asarray(resize_frame(np.asarray(obs["pixels"]["top"]),
                                        cfg.aloha_img_w, cfg.aloha_img_h), dtype=np.uint8)
    state = np.asarray(obs["agent_pos"], dtype=np.float32)
    tokens, image_mask, _ = native.flow.probe.encode(
        vlm, [Image.fromarray(raw_image, mode="RGB")], [str(cfg.task_text)], "cuda")
    normalized = native.flow.normalize_state("aloha", state, cfg)
    state_t = torch.from_numpy(normalized).unsqueeze(0).to("cuda")
    case = {"policy_sampling_seed": int(row["policy_sampling_seed"]),
            "source_replan_index": int(chunk_index)}
    x0, noise = native.explicit_x0(case, {"draw_id": "source"}, cfg, "cuda")
    with torch.inference_mode():
        sampled, random_calls = native.flow.native_sample_with_x0(
            head, tokens, state_t, image_mask.bool(), int(cfg.num_flow_steps), x0)
    if random_calls != 1:
        raise RuntimeError("Native action sampler did not use exactly one explicit noise tensor")
    chunk = native.flow.native_commands(
        "aloha", sampled[0].detach().float().cpu().numpy()[None, ...], cfg)[0].astype(np.float32)
    if chunk.shape != (16, 14) or not np.isfinite(chunk).all():
        raise RuntimeError(f"Invalid native replanned action chunk at index {chunk_index}")
    return chunk, {"replan_index": int(chunk_index), "x0_sha256": noise["x0_sha256"],
                   "image_sha256": array_sha(raw_image), "state_sha256": array_sha(state)}


def run_branch(env, row, trace, pre_snapshot, pre_obs, arrays, first_chunk,
               condition, cfg, vlm, head, native, torch, source_s10, source_s10_action):
    from scripts.analysis import aloha_same_state_branches as sim

    model, data = env.unwrapped._env.physics.model, env.unwrapped._env.physics.data
    env.reset(seed=int(row["environment_seed"]))
    sim.restore(model, data, pre_snapshot)
    env._elapsed_steps = int(row["pre_action_count"])
    if array_sha(sim.integration_state(model, data)) != array_sha(pre_snapshot):
        raise RuntimeError(f"Pre-contact restore mismatch: {row['case_id']}/{condition}")
    obs = pre_obs

    pre_count = int(row["pre_action_count"])
    if pre_count % 8:
        raise RuntimeError(f"Pre-contact state is not an eight-action query boundary: {row['case_id']}")
    horizon = int(cfg.sim_max_steps)
    if horizon != 400:
        raise RuntimeError(f"The archived benchmark replay cap is locked to 400, got {horizon}")
    action_chunk = np.asarray(first_chunk, dtype=np.float32)
    if action_chunk.shape != (16, 14) or not np.isfinite(action_chunk).all():
        raise RuntimeError(f"Invalid saved first action chunk: {row['case_id']}/{condition}")
    first_chunk = action_chunk.copy()
    rows = []
    streak = 0
    s10_action = None
    official_success = False
    all_saved_parity = True
    executed = 0
    replan_receipts = []

    for absolute_index in range(pre_count, horizon):
        if condition == "native" and absolute_index >= len(trace["action"]):
            raise RuntimeError(f"Native branch continued beyond its saved trace without termination: {row['case_id']}")
        if absolute_index > pre_count and (absolute_index - pre_count) % 8 == 0:
            chunk_index = absolute_index // 8
            action_chunk, receipt = query_policy(obs, chunk_index, row, vlm, head, cfg, native, torch)
            replan_receipts.append(receipt)
        offset = (absolute_index - pre_count) % 8
        action = action_chunk[offset].astype(np.float32, copy=True)
        pre_state = np.asarray(obs["agent_pos"], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        reward = int(reward)
        right, _left, table = sim.contact_row(model, data)
        exact_s10_step = bool(right and not table)
        streak = streak + 1 if exact_s10_step else 0
        if streak >= S10_STEPS and s10_action is None:
            s10_action = absolute_index + 1
        official_success = official_success or bool(info.get("is_success", reward >= 4)) or reward >= 4
        state = np.asarray(obs["agent_pos"], dtype=np.float32)
        native_action_match = None
        native_state_match = None
        native_reward_match = None
        if condition == "native" and absolute_index < len(trace["action"]):
            max_action_error = float(np.max(np.abs(action - trace["action"][absolute_index])))
            native_action_match = max_action_error <= ACTION_TOLERANCE
            native_state_match = bool(np.allclose(state, trace["next_state"][absolute_index],
                                                  atol=STATE_TOLERANCE, rtol=0))
            native_reward_match = reward == int(trace["reward"][absolute_index])
            all_saved_parity = all_saved_parity and native_action_match and native_state_match and native_reward_match
            if not all_saved_parity:
                raise RuntimeError(f"Native closed-loop action/state/reward diverged from saved trace at "
                                   f"action {absolute_index + 1}: {row['case_id']}")
        clear, table_top = sim.clearance(model, data, model.geom("red_box").id,
                                         model.geom("table").id)
        rows.append({
            "case_id": row["case_id"], "source_policy": row["source_policy"],
            "training_seed": int(row["training_seed"]), "initial_state_id": int(row["initial_state_id"]),
            "condition": condition, "action_1based_from_reset": absolute_index + 1,
            "action_after_patch_prefix_1based": absolute_index - pre_count + 1,
            "action_source": "saved_first_chunk" if absolute_index < pre_count + 8 else "native_replan",
            "replan_chunk_index": absolute_index // 8, "reward": reward,
            "official_success_seen": official_success, "exact_scoring_contact_off_table": exact_s10_step,
            "fresh_s10_streak": streak, "cube_table_contact": bool(table),
            "cube_bottom_clearance_m": float(clear), "table_top_z_m": float(table_top),
            "cube_xyz_m": np.asarray(data.geom_xpos[model.geom("red_box").id], dtype=float).tolist(),
            "post_agent_state_sha256": array_sha(state), "action_sha256": array_sha(action),
            "native_action_match_saved": native_action_match,
            "native_state_match_saved": native_state_match,
            "native_reward_match_saved": native_reward_match,
            "terminated": bool(terminated), "truncated": bool(truncated),
        })
        executed += 1
        if s10_action is not None or official_success or terminated or truncated:
            break

    s10 = s10_action is not None
    if s10:
        status = "fresh_s10"
    elif official_success:
        status = "official_success_without_fresh_s10"
    elif rows and rows[-1]["truncated"]:
        status = "cap_400_without_fresh_s10"
    elif rows and rows[-1]["terminated"]:
        status = "terminated_without_fresh_s10"
    else:
        status = "incomplete"
    parity = None
    if condition == "native":
        parity = bool(s10 == source_s10 and (not s10 or s10_action == source_s10_action)
                      and all_saved_parity)
        if not parity:
            raise RuntimeError(f"Native endpoint does not reproduce saved-trace S10 outcome/action: {row['case_id']} "
                               f"expected={source_s10}/{source_s10_action}, observed={s10}/{s10_action}")

    summary = {
        "case_id": row["case_id"], "policy": row["source_policy"], "source_policy": row["source_policy"],
        "training_seed": int(row["training_seed"]), "reset_id": int(row["initial_state_id"]),
        "reset_hash": row["source_reset_state_sha256"], "source_group": row["selected_group"],
        "split": row["split"], "coverage_group": row["coverage_group"], "condition": condition,
        "fresh_s10": s10, "branch_status": status,
        "native_prefix_parity": ("pass" if condition == "native" else "not_applicable_patched_prefix"),
        "native_full_rollout_parity": parity,
        "source_s10_by_400": source_s10,
        "source_s10_by_560": bool(source_s10_action is not None),
        "source_saved_trace_s10_action": source_s10_action,
        "first_fresh_s10_action": s10_action, "official_success": official_success,
        "max_reward": max((step["reward"] for step in rows), default=None),
        "steps_from_reset": pre_count + executed, "pre_dispatch_action_count": pre_count,
        "source_saved_trace_steps": len(trace["action"]), "branch_actions_executed": executed,
        "source_contact_action_1based": int(row["contact_action_1based"]),
        "source_contact_frame_origin": row["contact_frame_origin"],
        "first8_actions_sha256": array_sha(first_chunk[:8]),
        "checkpoint_sha256": row["model_checkpoint_sha256"],
        "source_trace_sha256": row["source_trace_sha256"],
        "native_replans": len(replan_receipts), "replan_receipts": replan_receipts,
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-trajectories", type=int, default=None,
                        help="run a prefix of eligible source paths for smoke and runtime estimate")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.max_trajectories is not None and args.max_trajectories < 1:
        parser.error("--max-trajectories must be positive")

    input_manifest_path = INPUT_DIR / "manifest.json"
    input_rows_path = INPUT_DIR / "observation_inputs.csv"
    input_npz_path = INFERENCE_DIR / "patched_actions_and_adapter_outputs.npz"
    input_run_manifest_path = INFERENCE_DIR / "run_manifest.json"
    for path in (input_manifest_path, input_rows_path, input_npz_path, input_run_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required feature-patch result is missing: {path}")
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    run_manifest = json.loads(input_run_manifest_path.read_text(encoding="utf-8"))
    if input_manifest.get("status") != "complete" or run_manifest.get("status") != "complete":
        raise ValueError("Feature-patch inputs and inference must both be complete")
    if run_manifest.get("smoke_run") is not False or run_manifest.get("source_trajectory_count") != 52:
        raise ValueError("Full-cohort feature-patch inference is required before branch replay")
    if sha_file(input_rows_path) != run_manifest["input_rows_sha256"]:
        raise ValueError("Feature-patch input row digest differs from completed inference")
    rows = [row for row in read_csv(input_rows_path) if row["status"] == "eligible"]
    if len(rows) != 52:
        raise ValueError(f"Expected 52 eligible source paths, got {len(rows)}")
    if args.max_trajectories:
        rows = rows[:args.max_trajectories]
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output folder must be empty: {output}")

    selection_labels = load_selection_labels()
    with np.load(INPUT_DIR / "temporal_patch_inputs.npz", allow_pickle=False) as archive:
        input_arrays = {key: archive[key].copy() for key in archive.files}
    with np.load(input_npz_path, allow_pickle=False) as archive:
        actions = {key: archive[key].copy() for key in archive.files if key.endswith("__actions")}
    expected_conditions = {"pre_native", "pre_roi_contact", "pre_background_contact"}
    for row in rows:
        for condition in expected_conditions:
            key = f"{row['case_id']}__{row['source_policy']}__{condition}__actions"
            if key not in actions or actions[key].shape != (16, 14):
                raise ValueError(f"Missing first-chunk prediction {key}")

    from scripts.analysis.run_aloha_rescue_feature_trace import prepare_native_runtime
    torch, native, runtime = prepare_native_runtime({})
    torch.backends.cuda.matmul.allow_tf32 = False
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from configs.registry import get_config
    from scripts.analysis import aloha_same_state_branches as sim

    summary_rows, action_rows = [], []
    run_record = {
        "schema": "aloha_temporal_feature_patch_branches_v1", "status": "running",
        "selected_trajectory_count": len(rows), "input_manifest_sha256": sha_file(input_manifest_path),
        "offline_inference_manifest_sha256": sha_file(input_run_manifest_path),
        "input_action_archive_sha256": sha_file(input_npz_path), "runtime": runtime,
        "model_training_performed": False, "new_random_environment_starts": False,
        "branch_conditions": list(CONDITIONS), "benchmark_episode_cap_actions": 400,
        "endpoint": "fresh exact named right donor scoring finger contact with red_box and no table contact for 10 consecutive post-action samples",
    }
    write_json(output / "run_manifest.json", run_record)
    started = time.time()
    config = get_config("aloha", "exp05")
    env = gym.make(config.env_id, obs_type="pixels_agent_pos", max_episode_steps=config.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    try:
        grouped = {}
        for row in rows:
            grouped.setdefault((int(row["training_seed"]), row["source_policy"]), []).append(row)
        for (seed, policy), policy_rows in sorted(grouped.items()):
            vlm, head, cfg, loaded = native.flow.probe.load_modules(
                "aloha", MODEL_KEYS[policy], seed, "cuda")
            if loaded.get("checkpoint_sha256") != policy_rows[0]["model_checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint hash changed for {seed}/{policy}")
            if (int(cfg.action_horizon), int(cfg.inference_horizon), int(cfg.action_dim),
                    int(cfg.sim_max_steps), int(cfg.num_flow_steps)) != (16, 8, 14, 400, 3):
                raise RuntimeError(f"Unexpected locked action/horizon config for {seed}/{policy}")
            for row in policy_rows:
                trace = load_trace(row)
                obs, pre_snapshot, _image, _state = replay_to_dispatch(env, row, trace, input_arrays)
                selection_row = selection_labels[seed, int(row["initial_state_id"])]
                source_s10, source_s10_action = source_s10_at_400(selection_row, policy)
                per_condition = {}
                for condition, query_condition_name in CONDITIONS.items():
                    key = f"{row['case_id']}__{policy}__{query_condition_name}__actions"
                    first_chunk = actions[key]
                    native_prefix_match = float(np.max(np.abs(
                        first_chunk[:8] - trace["action"][int(row["pre_action_count"]):int(row["pre_action_count"]) + 8]))) <= ACTION_TOLERANCE
                    if condition == "native" and not native_prefix_match:
                        raise RuntimeError(f"Native prefix parity failed before simulator branch: {row['case_id']}")
                    summary, steps = run_branch(
                        env, row, trace, pre_snapshot, obs, input_arrays, first_chunk,
                        condition, cfg, vlm, head, native, torch, source_s10, source_s10_action)
                    summary["native_prefix_parity"] = "pass" if native_prefix_match else "patched_prefix_expected_change"
                    summary["seed_split"] = row["split"]
                    per_condition[condition] = summary
                    summary_rows.append(summary)
                    action_rows.extend(steps)
                    write_csv(output / "branch_summary.partial.csv", summary_rows)
                    write_csv(output / "branch_steps.partial.csv", action_rows)
                    run_record.update({"completed_branch_count": len(summary_rows),
                                       "completed_trajectory_count": len(summary_rows) // 3,
                                       "elapsed_seconds": time.time() - started})
                    write_json(output / "run_manifest.json", run_record)
                # Verify the result used by later causal summaries was a valid native comparator.
                if per_condition["native"]["native_full_rollout_parity"] is not True:
                    raise RuntimeError(f"Native baseline failed saved-trace S10 parity: {row['case_id']}")
            del head, vlm
            torch.cuda.empty_cache()
    finally:
        env.close()

    write_csv(output / "branch_summary.csv", summary_rows)
    write_csv(output / "branch_steps.csv", action_rows)
    run_record.update({"status": "complete", "branch_count": len(summary_rows),
                       "eligible_source_trajectory_count": len(rows),
                       "distinct_reset_count": len({r['source_reset_state_sha256'] for r in rows}),
                       "action_row_count": len(action_rows), "wall_seconds": time.time() - started,
                       "branch_summary_sha256": sha_file(output / "branch_summary.csv"),
                       "branch_steps_sha256": sha_file(output / "branch_steps.csv"),
                       "native_full_rollout_parity_all_passed": all(
                           r["native_full_rollout_parity"] is True for r in summary_rows if r["condition"] == "native")})
    write_json(output / "run_manifest.json", run_record)
    print(json.dumps({key: run_record[key] for key in (
        "status", "branch_count", "eligible_source_trajectory_count", "distinct_reset_count",
        "wall_seconds", "native_full_rollout_parity_all_passed")}, indent=2))


if __name__ == "__main__":
    main()
