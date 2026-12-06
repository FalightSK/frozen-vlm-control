"""Replay the locked ALOHA matched trajectories and log physical geometry.

This uses only the commands already stored in the per-episode NPZ traces. It
does not load a policy, checkpoint, or GPU model. Each log row describes the
state immediately after one archived command; action/chunk indices are
one-based/zero-based respectively.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SELECTION = ROOT / "docs/analysis/aloha_matched_trajectory_probe/selection/selected_40.csv"
OUT = ROOT / "docs/analysis/aloha_matched_trajectory_probe/physics"
ACTION_DIM = 14
EXECUTED_ACTIONS_PER_CHUNK = 8
STATE_TOLERANCE = 1e-6
GEOMETRIC_LIFT_CLEARANCE_M = 0.020
MODEL_FILES = {
    "GR00T": ("groot", "GR00T"),
    "Qwen": ("qwen", "Qwen"),
}
FINGER_NAMES = {
    "donor_left": "vx300s_right/10_left_gripper_finger",
    "donor_right": "vx300s_right/10_right_gripper_finger",
    "receiver_left": "vx300s_left/10_left_gripper_finger",
    "receiver_right": "vx300s_left/10_right_gripper_finger",
}
TOOL_BODY_NAMES = {"donor": "vx300s_right/gripper_link", "receiver": "vx300s_left/gripper_link"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_file_unchanged(path: Path, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"Input changed during replay; refusing to publish outputs: {path} "
            f"(started {expected_sha256}, now {actual})")


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def action_chunk_id(action_step_1based: int, actions_per_chunk: int = EXECUTED_ACTIONS_PER_CHUNK) -> int:
    if action_step_1based < 1 or actions_per_chunk < 1:
        raise ValueError("action step and chunk length must be positive")
    return (action_step_1based - 1) // actions_per_chunk


def _max_abs_diff(actual: np.ndarray, expected: np.ndarray) -> float:
    actual64 = np.asarray(actual, dtype=np.float64)
    expected64 = np.asarray(expected, dtype=np.float64)
    if not np.all(np.isfinite(actual64)) or not np.all(np.isfinite(expected64)):
        raise ValueError("state parity inputs contain a non-finite value")
    return float(np.max(np.abs(actual64 - expected64)))


def _resolve_input(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _name(model, mujoco, obj_type, index: int) -> str:
    return mujoco.mj_id2name(model, obj_type, int(index)) or ""


def _contact_snapshot(model, data, mujoco, geom_ids: dict[str, int]) -> dict[str, Any]:
    box_id = geom_ids["red_box"]
    pairs = []
    counts = {name: 0 for name in FINGER_NAMES}
    minimum_distance = {name: None for name in FINGER_NAMES}
    maximum_force = {name: 0.0 for name in FINGER_NAMES}
    table_count = 0
    table_minimum_distance = None
    table_maximum_force = 0.0
    for contact_index, contact in enumerate(data.contact[:data.ncon]):
        first, second = int(contact.geom1), int(contact.geom2)
        pair = {_name(model, mujoco, mujoco.mjtObj.mjOBJ_GEOM, first),
                _name(model, mujoco, mujoco.mjtObj.mjOBJ_GEOM, second)}
        if box_id not in (first, second):
            continue
        other_name = next((name for name in pair if name != "red_box"), "")
        pairs.append(sorted(pair))
        force = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, contact_index, force)
        force_norm = float(np.linalg.norm(force))
        for finger_name, geom_name in FINGER_NAMES.items():
            if other_name == geom_name:
                counts[finger_name] += 1
                distance = float(contact.dist)
                minimum_distance[finger_name] = (distance if minimum_distance[finger_name] is None
                                                 else min(minimum_distance[finger_name], distance))
                maximum_force[finger_name] = max(maximum_force[finger_name], force_norm)
        if other_name == "table":
            table_count += 1
            distance = float(contact.dist)
            table_minimum_distance = (distance if table_minimum_distance is None
                                      else min(table_minimum_distance, distance))
            table_maximum_force = max(table_maximum_force, force_norm)
    donor_count = counts["donor_left"] + counts["donor_right"]
    receiver_count = counts["receiver_left"] + counts["receiver_right"]
    return {
        **{f"{name}_cube_contact_count": count for name, count in counts.items()},
        **{f"{name}_cube_contact_pair_min_dist_m": minimum_distance[name] for name in FINGER_NAMES},
        **{f"{name}_cube_contact_pair_max_force_norm": maximum_force[name] for name in FINGER_NAMES},
        "donor_cube_contact_any": donor_count > 0,
        "donor_cube_contact_count": donor_count,
        "receiver_cube_contact_any": receiver_count > 0,
        "receiver_cube_contact_count": receiver_count,
        "cube_table_contact": table_count > 0,
        "cube_table_contact_count": table_count,
        "cube_table_contact_pair_min_dist_m": table_minimum_distance,
        "cube_table_contact_pair_max_force_norm": table_maximum_force,
        "cube_contact_geom_pairs_json": json.dumps(sorted(pairs), separators=(",", ":")),
    }


def _clearance(model, data, box_id: int, table_id: int) -> tuple[float, float]:
    mesh_id = int(model.geom_dataid[table_id])
    start, count = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    verts = model.mesh_vert[start:start + count]
    table_rotation = data.geom_xmat[table_id].reshape(3, 3)
    verts_world = verts @ table_rotation.T + data.geom_xpos[table_id]
    table_top_z = float(verts_world[:, 2].max())
    half_size = model.geom_size[box_id]
    corners = np.asarray([[sx * half_size[0], sy * half_size[1], sz * half_size[2]]
                          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    box_rotation = data.geom_xmat[box_id].reshape(3, 3)
    box_world = corners @ box_rotation.T + data.geom_xpos[box_id]
    return float(box_world[:, 2].min() - table_top_z), table_top_z


def _pose_snapshot(model, data, mujoco, geom_ids: dict[str, int], body_ids: dict[str, int]) -> dict[str, Any]:
    box_id = geom_ids["red_box"]
    cube_xyz = np.asarray(data.geom_xpos[box_id], dtype=np.float64)
    cube_rotation = np.asarray(data.geom_xmat[box_id], dtype=np.float64).reshape(3, 3)
    clearance, table_top = _clearance(model, data, box_id, geom_ids["table"])
    fields: dict[str, Any] = {
        "cube_x_m": float(cube_xyz[0]), "cube_y_m": float(cube_xyz[1]), "cube_z_m": float(cube_xyz[2]),
        "cube_bottom_clearance_m": clearance, "table_top_z_m": table_top,
        "cube_bottom_clearance_ge_2cm_absolute": clearance >= GEOMETRIC_LIFT_CLEARANCE_M,
    }
    for name, geom_id in geom_ids.items():
        if not name.startswith("finger_"):
            continue
        xyz = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
        relative = cube_xyz - xyz
        short = name.removeprefix("finger_")
        fields.update({
            f"{short}_finger_x_m": float(xyz[0]),
            f"{short}_finger_y_m": float(xyz[1]),
            f"{short}_finger_z_m": float(xyz[2]),
            f"cube_minus_{short}_finger_x_m": float(relative[0]),
            f"cube_minus_{short}_finger_y_m": float(relative[1]),
            f"cube_minus_{short}_finger_z_m": float(relative[2]),
            f"cube_{short}_finger_center_distance_m": float(np.linalg.norm(relative)),
            f"cube_{short}_finger_surface_distance_m": float(mujoco.mj_geomDistance(
                model, data, box_id, geom_id, 10.0, None)),
        })
        fields[f"cube_{short}_finger_surface_touch_le_1e6m"] = (
            fields[f"cube_{short}_finger_surface_distance_m"] <= 1e-6)
    for side, body_id in body_ids.items():
        tool_xyz = np.asarray(data.xpos[body_id], dtype=np.float64)
        tool_rotation = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
        relative_xyz = tool_rotation.T @ (cube_xyz - tool_xyz)
        relative_rotation = tool_rotation.T @ cube_rotation
        fields.update({
            f"cube_minus_{side}_tool_x_m": float(relative_xyz[0]),
            f"cube_minus_{side}_tool_y_m": float(relative_xyz[1]),
            f"cube_minus_{side}_tool_z_m": float(relative_xyz[2]),
            f"cube_in_{side}_tool_rotation_matrix": json.dumps(
                relative_rotation.reshape(-1).tolist(), separators=(",", ":")),
        })
    for side, first, second in (("donor", "donor_left", "donor_right"),
                                ("receiver", "receiver_left", "receiver_right")):
        first_xyz = np.asarray(data.geom_xpos[geom_ids[f"finger_{first}"]], dtype=np.float64)
        second_xyz = np.asarray(data.geom_xpos[geom_ids[f"finger_{second}"]], dtype=np.float64)
        fields[f"{side}_finger_geom_center_gap_m"] = float(np.linalg.norm(first_xyz - second_xyz))
        fields[f"{side}_finger_geom_surface_gap_m"] = float(mujoco.mj_geomDistance(
            model, data, geom_ids[f"finger_{first}"], geom_ids[f"finger_{second}"], 10.0, None))
    return fields


def _robot_control_snapshot(model, data) -> dict[str, float]:
    # qpos/ctrl indices follow the names in the shipped Gym-Aloha model.
    return {
        "left_finger_joint_qpos_0_rad": float(data.qpos[6]),
        "left_finger_joint_qpos_1_rad": float(data.qpos[7]),
        "right_finger_joint_qpos_0_rad": float(data.qpos[14]),
        "right_finger_joint_qpos_1_rad": float(data.qpos[15]),
        "left_finger_joint_gap_rad": float(data.qpos[6] - data.qpos[7]),
        "right_finger_joint_gap_rad": float(data.qpos[14] - data.qpos[15]),
        "left_finger_ctrl_0": float(data.ctrl[6]),
        "left_finger_ctrl_1": float(data.ctrl[7]),
        "right_finger_ctrl_0": float(data.ctrl[14]),
        "right_finger_ctrl_1": float(data.ctrl[15]),
    }


def _trace_for(row: dict[str, str], prefix: str, expected_model: str) -> dict[str, Any]:
    trace_path = _resolve_input(row[f"{prefix}_trace_path"])
    trace_hash = sha256_file(trace_path)
    if trace_hash != row[f"{prefix}_trace_sha256"]:
        raise ValueError(f"Trace checksum mismatch: {trace_path}")
    result_path = _resolve_input(row[f"{prefix}_result_record_path"])
    result_hash = sha256_file(result_path)
    if result_hash != row[f"{prefix}_result_record_sha256"]:
        raise ValueError(f"Result checksum mismatch: {result_path}")
    record = json.loads(result_path.read_text(encoding="utf-8"))
    index = int(row[f"{prefix}_trace_episode_index"])
    episode = record["episodes"][index]
    if (int(episode["initial_state_id"]) != int(row["initial_state_id"])
            or int(episode["environment_seed"]) != int(row["environment_seed"])
            or int(episode["policy_sampling_seed"]) != int(row["policy_sampling_seed"])
            or episode["initial_state_sha256"] != row["reset_state_sha256"]
            or episode["initial_observation_sha256"] != row["initial_observation_sha256"]):
        raise ValueError(f"Locked result episode does not match selected reset: {expected_model}/{row['initial_state_id']}")
    if episode.get("backbone") not in (None, expected_model):
        raise ValueError(f"Result backbone mismatch: {episode.get('backbone')} != {expected_model}")
    with np.load(trace_path, allow_pickle=False) as archive:
        if int(archive["initial_state_ids"][index]) != int(row["initial_state_id"]):
            raise ValueError(f"Trace episode ID mismatch: {expected_model}/{row['initial_state_id']}")
        member_prefix = f"ep{index:04d}_"
        expected_prefix = row[f"{prefix}_trace_member_prefix"]
        if member_prefix != expected_prefix:
            raise ValueError(f"Trace member prefix mismatch: {member_prefix} != {expected_prefix}")
        actions, states, next_states, rewards = (
            np.asarray(archive[member_prefix + name]).copy()
            for name in ("action", "state", "next_state", "reward"))
    count = len(actions)
    if (actions.shape != (count, ACTION_DIM) or states.shape != (count, ACTION_DIM)
            or next_states.shape != (count, ACTION_DIM) or rewards.shape != (count,)):
        raise ValueError(f"Unexpected archived trace shapes for {expected_model}/{row['initial_state_id']}")
    if not all(np.all(np.isfinite(array)) for array in (actions, states, next_states, rewards)):
        raise ValueError(f"Non-finite archived trace value for {expected_model}/{row['initial_state_id']}")
    if (count != int(row[f"{prefix}_trace_steps"]) or count != int(episode["steps"])
            or count > int(row["archived_command_horizon_limit"])):
        raise ValueError(f"Trace/result/selection lengths differ for {expected_model}/{row['initial_state_id']}")
    return {"trace_path": trace_path, "trace_sha256": trace_hash,
            "result_path": result_path, "result_sha256": result_hash,
            "episode_index": index, "episode": episode, "actions": actions,
            "states": states, "next_states": next_states, "rewards": rewards}


def replay_one(env, selection_row: dict[str, str], model_name: str,
               mujoco, state_hash, image_hash) -> tuple[list[dict], dict]:
    prefix, expected_model = MODEL_FILES[model_name]
    source = _trace_for(selection_row, prefix, expected_model)
    episode = source["episode"]
    actions, states, next_states, rewards = (source[k] for k in ("actions", "states", "next_states", "rewards"))
    task = env.unwrapped._env.task
    original_get_observation = task.get_observation
    original_format = env.unwrapped._format_raw_obs
    obs, _ = env.reset(seed=int(selection_row["environment_seed"]))
    physics = env.unwrapped._env.physics
    initial_state_match = state_hash(physics.data) == selection_row["reset_state_sha256"]
    initial_image_match = image_hash(obs["pixels"]["top"]) == selection_row["initial_observation_sha256"]
    if not initial_state_match or not initial_image_match:
        raise RuntimeError(f"Locked initial state/image hash mismatch: {model_name}/{selection_row['initial_state_id']}")
    if _max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), states[0]) > STATE_TOLERANCE:
        raise RuntimeError(f"Initial observation/state mismatch: {model_name}/{selection_row['initial_state_id']}")

    def state_only_observation(self, sim_physics):
        return {"qpos": self.get_qpos(sim_physics)}

    def state_only_format(self, raw):
        return {"agent_pos": raw["qpos"]}

    task.get_observation = state_only_observation.__get__(task)
    env.unwrapped._format_raw_obs = state_only_format.__get__(env.unwrapped)
    model = getattr(physics.model, "ptr", physics.model)
    data = getattr(physics.data, "ptr", physics.data)
    # Use MuJoCo's name lookup against the same model that advances the trace.
    geom_ids = {"red_box": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_box"),
                "table": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")}
    geom_ids.update({f"finger_{key}": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                     for key, name in FINGER_NAMES.items()})
    body_ids = {side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                for side, name in TOOL_BODY_NAMES.items()}
    if any(int(value) < 0 for value in (*geom_ids.values(), *body_ids.values())):
        raise RuntimeError("Required cube/table/finger/tool geometry is missing from Gym-Aloha")
    contact_geom_names = ["red_box", "table", *FINGER_NAMES.values()]
    contact_geom_margin_gap = {
        name: {"margin_m": float(model.geom_margin[geom_ids["red_box"] if name == "red_box"
                                                  else geom_ids["table"] if name == "table"
                                                  else geom_ids[f"finger_{next(k for k, v in FINGER_NAMES.items() if v == name)}"]]),
               "gap_m": float(model.geom_gap[geom_ids["red_box"] if name == "red_box"
                                              else geom_ids["table"] if name == "table"
                                              else geom_ids[f"finger_{next(k for k, v in FINGER_NAMES.items() if v == name)}"]])}
        for name in contact_geom_names
    }
    if any(value["margin_m"] != 0.0 or value["gap_m"] != 0.0 for value in contact_geom_margin_gap.values()):
        raise RuntimeError(f"Contact geometry margin/gap is nonzero; contact semantics must be re-audited: {contact_geom_margin_gap}")

    reset_contacts = _contact_snapshot(model, data, mujoco, geom_ids)
    reset_pose = _pose_snapshot(model, data, mujoco, geom_ids, body_ids)
    initial_cube_clearance = float(reset_pose["cube_bottom_clearance_m"])
    table_contact_seen = bool(reset_contacts["cube_table_contact"])
    rows = []
    max_pre_error = max_post_error = 0.0
    reward_mismatches = 0
    first_donor_contact = None
    first_named_donor_contact = None
    first_exact_r2 = None
    first_receiver_contact = None
    first_table_contact = 0 if table_contact_seen else None
    first_post_table_contact_lift = None
    donor_free_contact_streak = 0
    s10_confirmation = None
    terminated_at_end = truncated_at_end = False
    last_reward = None
    try:
        for index, action in enumerate(actions):
            step = index + 1
            pre_state = np.asarray(obs["agent_pos"], dtype=np.float32)
            pre_error = _max_abs_diff(pre_state, states[index])
            if pre_error > STATE_TOLERANCE:
                raise RuntimeError(f"Pre-state differs at {model_name}/{selection_row['initial_state_id']}/{step}")
            max_pre_error = max(max_pre_error, pre_error)
            pre_contacts = _contact_snapshot(model, data, mujoco, geom_ids)
            pre_pose = _pose_snapshot(model, data, mujoco, geom_ids, body_ids)
            pre_gripper = _robot_control_snapshot(model, data)
            table_contact_seen_before_action = table_contact_seen
            obs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
            post_state = np.asarray(obs["agent_pos"], dtype=np.float32)
            post_error = _max_abs_diff(post_state, next_states[index])
            if post_error > STATE_TOLERANCE:
                raise RuntimeError(f"Post-state differs at {model_name}/{selection_row['initial_state_id']}/{step}")
            max_post_error = max(max_post_error, post_error)
            reward_match = int(reward) == int(rewards[index])
            if not reward_match:
                reward_mismatches += 1
                raise RuntimeError(f"Reward differs at {model_name}/{selection_row['initial_state_id']}/{step}")
            post_contacts = _contact_snapshot(model, data, mujoco, geom_ids)
            post_pose = _pose_snapshot(model, data, mujoco, geom_ids, body_ids)
            post_gripper = _robot_control_snapshot(model, data)
            donor = bool(post_contacts["donor_cube_contact_any"])
            receiver = bool(post_contacts["receiver_cube_contact_any"])
            named_donor_contact = bool(post_contacts["donor_right_cube_contact_count"])
            if donor and first_donor_contact is None:
                first_donor_contact = step
            if named_donor_contact and first_named_donor_contact is None:
                first_named_donor_contact = step
            exact_r2 = named_donor_contact and not bool(post_contacts["cube_table_contact"])
            if exact_r2 and first_exact_r2 is None:
                first_exact_r2 = step
            if receiver and first_receiver_contact is None:
                first_receiver_contact = step
            if post_contacts["cube_table_contact"] and first_table_contact is None:
                first_table_contact = step
            lift_after_table_contact = (
                table_contact_seen_before_action and named_donor_contact
                and not bool(post_contacts["cube_table_contact"])
                and float(post_pose["cube_bottom_clearance_m"]) >= GEOMETRIC_LIFT_CLEARANCE_M
            )
            if lift_after_table_contact and first_post_table_contact_lift is None:
                first_post_table_contact_lift = step
            donor_free_contact_streak = donor_free_contact_streak + 1 if exact_r2 else 0
            if donor_free_contact_streak == 10 and s10_confirmation is None:
                s10_confirmation = step

            record = {
                "cohort_group_s10_by560": selection_row["cohort_group_s10_by560"],
                "split": selection_row["split"], "training_seed": int(selection_row["training_seed"]),
                "initial_state_id": int(selection_row["initial_state_id"]),
                "coverage_group": selection_row["coverage_group"], "backbone": model_name,
                "episode_trace_index": source["episode_index"],
                "trace_sha256": source["trace_sha256"],
                "archived_action_count": len(actions), "action_step_1based": step,
                "executed_command_chunk_id_0based": action_chunk_id(step),
                "chunk_action_index_1based": (step - 1) % EXECUTED_ACTIONS_PER_CHUNK + 1,
                "action_is_final_archived_step": step == len(actions),
                "pre_state_max_abs_error": pre_error, "post_state_max_abs_error": post_error,
                "saved_reward": int(rewards[index]), "replayed_reward": int(reward),
                "reward_exact_match": reward_match,
                "terminated": bool(terminated), "truncated": bool(truncated),
                "left_gripper_action_target_dim6": float(action[6]),
                "donor_gripper_action_target_dim13": float(action[13]),
                "pre_observation_left_gripper_state_dim6": float(pre_state[6]),
                "pre_observation_donor_gripper_state_dim13": float(pre_state[13]),
                "post_observation_left_gripper_state_dim6": float(post_state[6]),
                "post_observation_donor_gripper_state_dim13": float(post_state[13]),
                "table_contact_seen_before_action": table_contact_seen_before_action,
                "post_table_contact_seen_so_far": table_contact_seen_before_action or bool(post_contacts["cube_table_contact"]),
                "first_post_table_contact_lift_2cm_with_named_donor_contact": lift_after_table_contact,
                "post_exact_R2_named_donor_contact_off_table": exact_r2,
                "cube_bottom_clearance_gain_from_reset_m": float(post_pose["cube_bottom_clearance_m"] - initial_cube_clearance),
                **{f"action_dim_{i:02d}": float(action[i]) for i in range(ACTION_DIM)},
                **{f"pre_{key}": value for key, value in pre_gripper.items()},
                **{f"post_{key}": value for key, value in post_gripper.items()},
                **{f"pre_{key}": value for key, value in pre_contacts.items()},
                **{f"post_{key}": value for key, value in post_contacts.items()},
                **{f"pre_{key}": value for key, value in pre_pose.items()},
                **{f"post_{key}": value for key, value in post_pose.items()},
            }
            rows.append(record)
            last_reward = int(reward)
            terminated_at_end, truncated_at_end = bool(terminated), bool(truncated)
            table_contact_seen = table_contact_seen_before_action or bool(post_contacts["cube_table_contact"])
            if terminated or truncated:
                if step != len(actions):
                    raise RuntimeError(f"Simulator ended before archive ended: {model_name}/{selection_row['initial_state_id']}/{step}")
                break
        if len(rows) != len(actions):
            raise RuntimeError(f"Replay did not consume full archive: {model_name}/{selection_row['initial_state_id']}")
    finally:
        task.get_observation = original_get_observation
        env.unwrapped._format_raw_obs = original_format

    result_episode = source["episode"]
    replay_success = last_reward == 4
    if bool(result_episode["is_success"]) != replay_success:
        raise RuntimeError(f"Terminal success mismatch: {model_name}/{selection_row['initial_state_id']}")
    if replay_success and (not terminated_at_end or truncated_at_end):
        raise RuntimeError(f"R4 episode did not terminate at archived terminal: {model_name}/{selection_row['initial_state_id']}")
    if not replay_success and len(actions) == int(selection_row["archived_command_horizon_limit"]):
        if terminated_at_end or not truncated_at_end:
            raise RuntimeError(f"400-step non-success archive was not truncated at horizon: {model_name}/{selection_row['initial_state_id']}")
    s10_source_step = (int(selection_row[f"{prefix}_s10_action_by560"])
                       if selection_row[f"{prefix}_s10_action_by560"] else None)
    s10_source_checkable = s10_source_step is None or s10_source_step <= len(actions)
    s10_source_parity = (s10_confirmation == s10_source_step) if s10_source_checkable else None
    if s10_source_checkable and not s10_source_parity:
        raise RuntimeError(
            f"Exact named-finger S10 differs from locked source label: {model_name}/"
            f"{selection_row['initial_state_id']} replay={s10_confirmation}, source={s10_source_step}")

    summary = {
        "cohort_group_s10_by560": selection_row["cohort_group_s10_by560"],
        "split": selection_row["split"], "training_seed": int(selection_row["training_seed"]),
        "initial_state_id": int(selection_row["initial_state_id"]),
        "coverage_group": selection_row["coverage_group"], "backbone": model_name,
        "environment_seed": int(selection_row["environment_seed"]),
        "policy_sampling_seed": int(selection_row["policy_sampling_seed"]),
        "reset_state_sha256": selection_row["reset_state_sha256"],
        "initial_observation_sha256": selection_row["initial_observation_sha256"],
        "initial_state_hash_match": initial_state_match,
        "initial_image_hash_match": initial_image_match,
        "reset_cube_bottom_clearance_m": initial_cube_clearance,
        "trace_path": relative_path(source["trace_path"]), "trace_sha256": source["trace_sha256"],
        "result_record_path": relative_path(source["result_path"]), "result_record_sha256": source["result_sha256"],
        "episode_trace_index": source["episode_index"], "saved_trace_steps": len(actions),
        "archived_action_horizon_limit": int(selection_row["archived_command_horizon_limit"]),
        "replayed_actions": len(rows),
        "max_pre_state_abs_error": max_pre_error, "max_post_state_abs_error": max_post_error,
        "state_tolerance": STATE_TOLERANCE,
        "state_parity_pass": max_pre_error <= STATE_TOLERANCE and max_post_error <= STATE_TOLERANCE,
        "reward_mismatch_count": reward_mismatches,
        "reward_parity_pass": reward_mismatches == 0,
        "replay_parity_pass": (initial_state_match and initial_image_match
                               and max_pre_error <= STATE_TOLERANCE
                               and max_post_error <= STATE_TOLERANCE
                               and reward_mismatches == 0),
        "final_reward": last_reward, "result_record_is_success": bool(result_episode["is_success"]),
        "terminated_on_last_saved_action": terminated_at_end,
        "truncated_on_last_saved_action": truncated_at_end,
        "first_donor_cube_contact_action_1based": first_donor_contact,
        "first_named_donor_right_finger_cube_contact_action_1based": first_named_donor_contact,
        "first_exact_R2_named_donor_contact_off_table_action_1based": first_exact_r2,
        "first_receiver_cube_contact_action_1based": first_receiver_contact,
        "first_cube_table_contact_action_1based": first_table_contact,
        "first_post_table_contact_cube_clearance_ge_0_02m_with_named_donor_contact_action_1based": first_post_table_contact_lift,
        "first_s10_confirmation_from_exact_named_donor_finger_pair_off_table_action_1based": s10_confirmation,
        "s10_source_parity_checkable": s10_source_checkable,
        "s10_source_parity_pass": s10_source_parity,
        "s10_action_by560": int(selection_row[f"{prefix}_s10_action_by560"])
            if selection_row[f"{prefix}_s10_action_by560"] else None,
        "r4_action_by560": int(selection_row[f"{prefix}_r4_action_by560"])
            if selection_row[f"{prefix}_r4_action_by560"] else None,
        "s10_source_status_relative_to_saved_trace": selection_row[f"{prefix}_s10_trace_status"],
        "s10_event_present_in_replayed_archive": bool(
            selection_row[f"{prefix}_s10_action_by560"]
            and int(selection_row[f"{prefix}_s10_action_by560"]) <= len(actions)),
        "s10_command_visibility": ("exact_s10_in_saved_commands" if s10_confirmation is not None else
            "s10_label_after_saved_command_horizon" if selection_row[f"{prefix}_s10_action_by560"]
            and int(selection_row[f"{prefix}_s10_action_by560"]) > len(actions) else
            "no_s10_event_by_560" if not selection_row[f"{prefix}_s10_action_by560"] else
            "label_in_archive_but_pair_rule_not_reproduced"),
        "r4_event_present_in_replayed_archive": bool(
            selection_row[f"{prefix}_r4_action_by560"]
            and int(selection_row[f"{prefix}_r4_action_by560"]) <= len(actions)),
        "contact_geom_margin_gap_m": json.dumps(contact_geom_margin_gap, sort_keys=True, separators=(",", ":")),
    }
    return rows, summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _package_file_hashes(package_path: Path) -> dict[str, str]:
    return {relative_path(path): sha256_file(path) for path in sorted(package_path.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".py", ".xml", ".mjcf"}}


def run(selection_path: Path, output_dir: Path, max_pairs: int | None = None) -> dict:
    selection_path = selection_path.resolve()
    output_dir = output_dir.resolve()
    selection_sha256 = sha256_file(selection_path)
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import gymnasium as gym
    import gym_aloha
    import mujoco
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
    from configs.registry import get_config

    execution_configs = {exp: get_config("aloha", exp) for exp in ("exp05", "exp06")}
    for exp, config in execution_configs.items():
        if config.inference_horizon != EXECUTED_ACTIONS_PER_CHUNK or config.action_dim != ACTION_DIM:
            raise ValueError(f"Unexpected action/chunk config for {exp}: "
                             f"action_dim={config.action_dim}, inference_horizon={config.inference_horizon}")

    with selection_path.open(newline="", encoding="utf-8-sig") as stream:
        selected = list(csv.DictReader(stream))
    if len(selected) != 40:
        raise ValueError(f"Locked selection must contain 40 reset pairs; found {len(selected)}")
    if max_pairs is not None:
        if not 1 <= max_pairs <= len(selected):
            raise ValueError("max_pairs must be in 1..40")
        selected = selected[:max_pairs]

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    step_rows: list[dict] = []
    summaries: list[dict] = []
    try:
        for pair_number, selection_row in enumerate(selected, 1):
            reset_id, seed = int(selection_row["initial_state_id"]), int(selection_row["training_seed"])
            print(f"[{pair_number}/{len(selected)}] {selection_row['cohort_group_s10_by560']} seed={seed} reset={reset_id}", flush=True)
            for model_name in MODEL_FILES:
                rows, summary = replay_one(env, selection_row, model_name, mujoco,
                                           _mujoco_state_sha256, _observation_image_sha256)
                step_rows.extend(rows)
                summaries.append(summary)
                print(f"  {model_name}: {summary['replayed_actions']} archived actions; "
                      f"S10={summary['first_s10_confirmation_from_exact_named_donor_finger_pair_off_table_action_1based']}; "
                      f"R4={summary['final_reward'] == 4}", flush=True)
    finally:
        env.close()

    # The selection is the analysis lock. A concurrent selector rewrite must
    # never leave a replay manifest claiming the new selection for old paths.
    assert_file_unchanged(selection_path, selection_sha256)

    output_dir.mkdir(parents=True, exist_ok=True)
    step_path = output_dir / "physics_per_step.csv.gz"
    summary_path = output_dir / "physics_episode_summary.csv"
    _write_csv(step_path, step_rows)
    _write_csv(summary_path, summaries)
    code_paths = [Path(__file__), ROOT / "envs/aloha_env.py",
                  ROOT / "scripts/analysis/run_aloha_equal_pickup_time.py",
                  ROOT / "configs/registry.py",
                  ROOT / "configs/aloha/exp01_baseline.py",
                  ROOT / "configs/aloha/exp05_groot_transfer.py",
                  ROOT / "configs/aloha/exp06_qwen3vl_transfer.py"]
    try:
        gym_version = importlib.metadata.version("gym-aloha")
    except importlib.metadata.PackageNotFoundError:
        gym_version = "unknown"
    manifest = {
        "purpose": "Exact MuJoCo replay of archived selected ALOHA commands with per-step geometry; no inference/training/new commands.",
        "selection_path": relative_path(selection_path), "selection_sha256": selection_sha256,
        "selected_pair_count": len(selected), "expected_pair_count": 40,
        "expected_policy_path_count": len(selected) * 2,
        "observed_policy_path_count": len(summaries),
        "observed_replayed_action_count": len(step_rows),
        "outcome_groups": {group: sum(r["cohort_group_s10_by560"] == group for r in summaries) // 2
                           for group in sorted({r["cohort_group_s10_by560"] for r in summaries})},
        "action_space_dimension": ACTION_DIM,
        "action_command_chunk_length": EXECUTED_ACTIONS_PER_CHUNK,
        "action_horizon_predicted": int(execution_configs["exp05"].action_horizon),
        "inference_horizon_executed": int(execution_configs["exp05"].inference_horizon),
        "action_step_indexing": "one-based; each row is the observation immediately after that saved action",
        "command_chunk_indexing": "zero-based; chunk_id=floor((action_step_1based-1)/8), based on execution order in the saved trace",
        "chunk_id_limitation": "The NPZ does not store inference-call IDs. IDs are reconstructed from the locked inference_horizon=8 config and action order; no model was queried.",
        "state_parity": f"Every saved pre-state and next-state compared to replay observation with rtol=0, atol={STATE_TOLERANCE}; any excess aborts.",
        "reward_parity": "Every replayed reward compared exactly with saved int reward; any mismatch aborts.",
        "initial_reset_verification": "Complete exposed MuJoCo integration-state SHA256 and raw top-camera image SHA256 checked against selected manifest for every path.",
        "geometry_semantics": {
            "cube_contact": "MuJoCo data.contact collision-pair detections for red_box; separate left/right geom channels for both arms, minimum signed pair distance, and maximum contact-force norm are recorded. S10 uses only the exact named donor geom vx300s_right/10_right_gripper_finger, matching the established contact_state helper; aggregate two-finger donor contact remains a separate physical channel. The run aborts if any relevant geom margin/gap is nonzero.",
            "cube_table_contact": "MuJoCo data.contact collision-pair detection red_box x table; minimum signed contact-pair distance and maximum contact-force norm are recorded.",
            "surface_touch": "Separate signed mj_geomDistance for each cube/finger pair; <=1e-6 m is flagged as surface-touch tolerance.",
            "clearance": "Minimum z of all eight transformed red_box corners minus maximum z of transformed table mesh vertices, measured after action.",
            "geometric_lift": f"First action after a prior cube-table contact with exact named donor finger contact, no current cube-table contact, and cube bottom clearance >= {GEOMETRIC_LIFT_CLEARANCE_M:.3f} m above the geometric table top. This operational gate confirms table contact was seen before lifting; it does not prove the cube had fully settled. Absolute clearance is retained at every pre/post state; the reset cube starts suspended, so an absolute threshold alone is not treated as pickup.",
            "relative_pose": "Cube position and rotation expressed in donor/receiver gripper_link frames; cube-to-each-finger center offsets, center distances, and signed MuJoCo surface distances are also recorded.",
            "actual_gripper": "Per-action finger joint qpos, actuator ctrl, observed gripper state, and target command dimensions 6 (left) and 13 (donor/right).",
        },
        "source_horizon": "Only the exact saved trace commands were executed; no step past archived_action_horizon_limit (400). Events labeled after the saved trace are censored and marked in episode summary.",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "mujoco": mujoco.__version__,
                    "gymnasium": gym.__version__, "gym_aloha": gym_version,
                    "cuda_used": False, "policy_model_loaded": False},
        "input_sha256": {relative_path(path): sha256_file(path) for path in code_paths if path.is_file()},
        "gym_aloha_source_sha256": _package_file_hashes(Path(gym_aloha.__file__).resolve().parent),
        "output_sha256": {step_path.name: sha256_file(step_path), summary_path.name: sha256_file(summary_path)},
        "all_initial_hashes_match": all(r["initial_state_hash_match"] and r["initial_image_hash_match"] for r in summaries),
        "all_state_and_reward_parity_pass": all(r["state_parity_pass"] and r["reward_parity_pass"] for r in summaries),
        "all_replay_parity_pass": all(r["replay_parity_pass"] for r in summaries),
        "all_checkable_s10_source_labels_match": all(
            r["s10_source_parity_pass"] is not False for r in summaries),
        "all_traces_consumed_exactly": all(r["replayed_actions"] == r["saved_trace_steps"] for r in summaries),
    }
    if max_pairs is not None:
        manifest["partial_smoke_run"] = True
    manifest_path = output_dir / "physics_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def self_check() -> None:
    assert [action_chunk_id(i) for i in (1, 8, 9, 16, 17)] == [0, 0, 1, 1, 2]
    for bad in (0, -1):
        try:
            action_chunk_id(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid action step accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECTION,
                        help="selected reset-pair CSV (default: the original locked cohort)")
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="directory for replay outputs; use a new directory to preserve prior results")
    parser.add_argument("--max-pairs", type=int, help="debug only: replay the first N selected pairs")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    out = args.output_dir / "_smoke" if args.max_pairs is not None else args.output_dir
    manifest = run(args.selection, out, max_pairs=args.max_pairs)
    print(json.dumps({key: manifest[key] for key in (
        "selected_pair_count", "observed_policy_path_count", "observed_replayed_action_count",
        "all_initial_hashes_match", "all_state_and_reward_parity_pass", "all_replay_parity_pass",
        "all_traces_consumed_exactly")}, indent=2))


if __name__ == "__main__":
    main()
