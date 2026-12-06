"""Replay locked ALOHA paths and save pre-contact/first-contact patch inputs.

The source is the already selected 40-reset paired benchmark cohort. This
script performs no policy inference, training, or new policy rollout. It only
replays archived actions to render observations and verifies saved physics.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("MUJOCO_GL", "glfw")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import gym_aloha  # noqa: F401
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from configs.registry import get_config
from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
from scripts.analysis import replay_aloha_matched_trajectory_physics as replay

SELECTION = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/selection/selected_40.csv"
METRICS = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physical_analysis/physical_path_metrics.csv"
STEP_LOG = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physics/physics_per_step.csv.gz"
PHYSICS_MANIFEST = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physics/physics_manifest.json"
PHYSICAL_ANALYSIS_MANIFEST = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physical_analysis/manifest.json"
FEATURE_TRACE_LOCK = ROOT / "docs/analysis/aloha_sustained_pickup/command_swap/feature_trace_v1/input_lock.json"
DEFAULT_OUTPUT = ROOT / "tmp/aloha_temporal_feature_patch"
MODELS = ("GR00T", "Qwen")
GROUPS = ("Both", "GR00T_only", "Qwen_only", "Neither")
TASK_TEXT = "Pick up the cube with the right arm and transfer it to the left arm."
STATE_TOLERANCE = replay.STATE_TOLERANCE
VISIBLE_IMAGE_BOUNDS = (0, 95, 640, 385)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    header = json.dumps((array.shape, array.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_locked_sources() -> tuple[dict, dict, dict[str, dict]]:
    physics_manifest = read_json(PHYSICS_MANIFEST)
    if (physics_manifest.get("selected_pair_count") != 40
            or physics_manifest.get("observed_policy_path_count") != 80
            or physics_manifest.get("all_initial_hashes_match") is not True
            or physics_manifest.get("all_state_and_reward_parity_pass") is not True
            or physics_manifest.get("all_replay_parity_pass") is not True):
        raise ValueError("The 40-reset archived physics replay manifest is incomplete or failed parity")
    if physics_manifest.get("selection_sha256") != sha256_file(SELECTION):
        raise ValueError("The selected 40-reset CSV differs from its replay manifest")
    if physics_manifest.get("output_sha256", {}).get("physics_per_step.csv.gz") != sha256_file(STEP_LOG):
        raise ValueError("The per-action physics log differs from its replay manifest")

    synthesis = read_json(PHYSICAL_ANALYSIS_MANIFEST)
    source_hashes = {Path(item["path"].replace("\\", "/")).as_posix(): item["sha256"]
                     for item in synthesis.get("inputs", [])}
    for path in (SELECTION, STEP_LOG):
        relative = path.relative_to(ROOT).as_posix()
        if source_hashes.get(relative) != sha256_file(path):
            raise ValueError(f"Descriptive physical-analysis manifest does not pin {relative}")

    feature_lock = read_json(FEATURE_TRACE_LOCK)
    hashes: dict[str, dict] = {}
    for case in feature_lock.get("cases", []):
        seed = int(case["training_seed"])
        for model in MODELS:
            digest = case.get("checkpoint_sha256_by_model", {}).get(model)
            if not digest:
                raise ValueError(f"Feature-trace lock lacks the {model} seed-{seed} checkpoint hash")
            prior = hashes.setdefault(model, {}).setdefault(seed, digest)
            if prior != digest:
                raise ValueError(f"Feature-trace lock has conflicting checkpoint hashes for {model}/seed-{seed}")
    checkpoint_files = {}
    folder_by_model = {"GR00T": "groot_transfer", "Qwen": "qwen3vl_transfer"}
    for model in MODELS:
        if set(hashes.get(model, {})) != {3, 4, 5}:
            raise ValueError(f"Feature-trace lock does not cover all training seeds for {model}")
        for seed, expected in hashes[model].items():
            relative = Path("asset/runs/aloha_progression_250_v1") / folder_by_model[model] / f"seed_{seed:03d}" / "checkpoints/focus_epoch_000250.pt"
            path = ROOT / relative
            actual = sha256_file(path) if path.is_file() else ""
            if actual != expected:
                raise ValueError(f"Checkpoint differs from the archived feature-trace lock: {relative}")
            checkpoint_files[f"{model}/seed_{seed}"] = {
                "path": relative.as_posix(), "sha256": actual, "size_bytes": path.stat().st_size,
            }
    return physics_manifest, synthesis, checkpoint_files


def read_step_log(path: Path) -> dict[tuple[int, int, str, int], dict[str, str]]:
    with gzip.open(path, "rt", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    result = {
        (int(row["training_seed"]), int(row["initial_state_id"]), row["backbone"],
         int(row["action_step_1based"])): row
        for row in rows
    }
    if len(result) != len(rows):
        raise ValueError("Duplicate source physics step records")
    return result


def model_row(selection: dict[str, str], model_name: str) -> dict[str, str]:
    prefix, expected_name = replay.MODEL_FILES[model_name]
    result = dict(selection)
    result.update({
        "environment_seed": selection["environment_seed"],
        "policy_sampling_seed": selection["policy_sampling_seed"],
        "reset_state_sha256": selection["reset_state_sha256"],
        "initial_observation_sha256": selection["initial_observation_sha256"],
        "archived_command_horizon_limit": selection["archived_command_horizon_limit"],
    })
    if expected_name == "GR00T":
        result.update({
            "groot_trace_path": selection["groot_trace_path"],
            "groot_trace_sha256": selection["groot_trace_sha256"],
            "groot_result_record_path": selection["groot_result_record_path"],
            "groot_result_record_sha256": selection["groot_result_record_sha256"],
            "groot_trace_episode_index": selection["groot_trace_episode_index"],
            "groot_trace_member_prefix": selection["groot_trace_member_prefix"],
            "groot_trace_steps": selection["groot_trace_steps"],
        })
    else:
        result.update({
            "qwen_trace_path": selection["qwen_trace_path"],
            "qwen_trace_sha256": selection["qwen_trace_sha256"],
            "qwen_result_record_path": selection["qwen_result_record_path"],
            "qwen_result_record_sha256": selection["qwen_result_record_sha256"],
            "qwen_trace_episode_index": selection["qwen_trace_episode_index"],
            "qwen_trace_member_prefix": selection["qwen_trace_member_prefix"],
            "qwen_trace_steps": selection["qwen_trace_steps"],
        })
    return result


def geom_ids_for(physics) -> dict[str, int]:
    model = getattr(physics.model, "ptr", physics.model)
    ids = {
        "red_box": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_box"),
        "table": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table"),
    }
    ids.update({f"finger_{name}": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                for name, geom in replay.FINGER_NAMES.items()})
    if any(value < 0 for value in ids.values()):
        raise RuntimeError("The configured ALOHA scene is missing cube/table/finger geometry")
    return ids


def geom_world_points(model, data, geom_id: int) -> np.ndarray:
    """Return corners of the geom's conservative oriented size bounds."""
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    if np.any(size <= 0):
        raise ValueError(f"Geometry has no positive size bounds: geom={geom_id}")
    local = np.asarray([[sx * size[0], sy * size[1], sz * size[2]]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return local @ rotation.T + center


def project_world(model, data, camera_id: int, points: np.ndarray, width: int, height: int) -> np.ndarray:
    camera_pos = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
    camera_rotation = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    cam_points = (points - camera_pos) @ camera_rotation
    depth = -cam_points[:, 2]
    if np.any(depth <= 1e-8):
        raise ValueError("A projected ROI point lies behind the ALOHA top camera")
    focal = 0.5 * height / np.tan(np.deg2rad(float(model.cam_fovy[camera_id])) / 2.0)
    return np.column_stack((width / 2.0 + focal * cam_points[:, 0] / depth,
                            height / 2.0 - focal * cam_points[:, 1] / depth))


def projected_roi(model, data, geom_ids: dict[str, int], camera_id: int,
                  width: int, height: int, margin: int = 14) -> tuple[list[int], dict]:
    selected = [geom_ids["red_box"], geom_ids["finger_donor_left"], geom_ids["finger_donor_right"]]
    pixel_groups = [project_world(model, data, camera_id, geom_world_points(model, data, geom_id), width, height)
                    for geom_id in selected]
    projected = np.concatenate(pixel_groups, axis=0)
    bbox = [max(0, int(np.floor(projected[:, 0].min())) - margin),
            max(0, int(np.floor(projected[:, 1].min())) - margin),
            min(width, int(np.ceil(projected[:, 0].max())) + margin + 1),
            min(height, int(np.ceil(projected[:, 1].max())) + margin + 1)]
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("Projected cube/gripper ROI is empty")
    return bbox, {
        "cube_and_donor_finger_geom_ids": [int(value) for value in selected],
        "projected_geometry_pixel_points": projected.round(3).tolist(),
        "bbox_xyxy_pixels": bbox,
        "margin_pixels": margin,
        "projection": "MuJoCo top-camera pose and vertical fovy, source 640x480 frame; each selected geom uses conservative geom-size oriented bounds",
    }


def boxes_overlap(first: list[int], second: list[int]) -> bool:
    return not (first[2] <= second[0] or second[2] <= first[0]
                or first[3] <= second[1] or second[3] <= first[1])


def robot_pixel_boxes(model, data, camera_id: int, width: int, height: int) -> list[list[int]]:
    boxes = []
    for geom_id in range(int(model.ngeom)):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if not body_name.startswith(("vx300s_left", "vx300s_right")):
            continue
        points = project_world(model, data, camera_id, geom_world_points(model, data, geom_id), width, height)
        lower = np.floor(points.min(axis=0) - 3).astype(int)
        upper = np.ceil(points.max(axis=0) + 4).astype(int)
        boxes.append([max(0, lower[0]), max(0, lower[1]), min(width, upper[0]), min(height, upper[1])])
    return boxes


def matched_background(pre: np.ndarray, contact: np.ndarray, roi: list[int],
                       obstacles: list[list[int]]) -> tuple[list[int], float]:
    height, width = pre.shape[:2]
    roi_width, roi_height = roi[2] - roi[0], roi[3] - roi[1]
    if roi_width >= width or roi_height >= height:
        raise ValueError(f"Cube/gripper ROI too large for a same-sized background control: {roi}")
    candidates = []
    step_x, step_y = max(8, roi_width // 5), max(8, roi_height // 5)
    left_bound, top_bound, right_bound, bottom_bound = VISIBLE_IMAGE_BOUNDS
    for top in range(top_bound, min(bottom_bound, height) - roi_height + 1, step_y):
        for left in range(left_bound, min(right_bound, width) - roi_width + 1, step_x):
            box = [left, top, left + roi_width, top + roi_height]
            if any(boxes_overlap(box, obstacle) for obstacle in obstacles):
                continue
            delta = np.abs(pre[top:top + roi_height, left:left + roi_width].astype(np.int16)
                           - contact[top:top + roi_height, left:left + roi_width].astype(np.int16))
            source_rgb = pre[top:top + roi_height, left:left + roi_width]
            visible_fraction = float(np.mean(np.max(source_rgb, axis=2) > 18))
            if visible_fraction < 0.90:
                continue
            score = float(delta.mean())
            distance = ((left + roi_width / 2 - (roi[0] + roi_width / 2)) ** 2
                        + (top + roi_height / 2 - (roi[1] + roi_height / 2)) ** 2)
            candidates.append((score, -distance, box))
    if not candidates:
        raise ValueError("No equal-size background ROI fits outside the cube/gripper ROI")
    score, _, box = min(candidates, key=lambda item: (item[0], item[1]))
    return box, score


def draw_pair(path: Path, pre: np.ndarray, contact: np.ndarray, roi: list[int], background: list[int],
              pre_count: int, contact_step: int) -> None:
    image = Image.new("RGB", (pre.shape[1] * 2, pre.shape[0] + 34), "white")
    image.paste(Image.fromarray(pre), (0, 34))
    image.paste(Image.fromarray(contact), (pre.shape[1], 34))
    draw = ImageDraw.Draw(image)
    draw.text((8, 9), f"Before real dispatch at action count {pre_count}", fill="black")
    draw.text((pre.shape[1] + 8, 9), f"First donor touch after action {contact_step}", fill="black")
    for x_offset in (0, pre.shape[1]):
        left, top, right, bottom = roi
        draw.rectangle((left + x_offset, top + 34, right + x_offset - 1, bottom + 33),
                      outline=(20, 210, 70), width=3)
        left, top, right, bottom = background
        draw.rectangle((left + x_offset, top + 34, right + x_offset - 1, bottom + 33),
                      outline=(30, 100, 255), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def source_physical_record(step_rows, seed: int, reset_id: int, model: str, step: int) -> dict[str, str]:
    key = (seed, reset_id, model, step)
    try:
        return step_rows[key]
    except KeyError as error:
        raise ValueError(f"Missing verified per-action physics row for {key}") from error


def capture_path(env, selection: dict[str, str], model_name: str, contact_step: int,
                 step_rows: dict) -> dict:
    prefix, expected = replay.MODEL_FILES[model_name]
    trace = replay._trace_for(selection, prefix, expected)
    actions, states, next_states, rewards = (trace[key] for key in ("actions", "states", "next_states", "rewards"))
    if not 1 <= contact_step <= len(actions):
        raise ValueError(f"Contact action is outside the saved trace: {selection['initial_state_id']}/{model_name}")
    dispatch_count = ((contact_step - 1) // 8) * 8
    obs, _ = env.reset(seed=int(selection["environment_seed"]))
    physics = env.unwrapped._env.physics
    if _mujoco_state_sha256(physics.data) != selection["reset_state_sha256"]:
        raise RuntimeError(f"Initial MuJoCo state hash mismatch: {model_name}/{selection['initial_state_id']}")
    if _observation_image_sha256(obs["pixels"]["top"]) != selection["initial_observation_sha256"]:
        raise RuntimeError(f"Initial image hash mismatch: {model_name}/{selection['initial_state_id']}")
    if replay._max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), states[0]) > STATE_TOLERANCE:
        raise RuntimeError(f"Initial state does not match saved trace: {model_name}/{selection['initial_state_id']}")

    pre_image = np.asarray(obs["pixels"]["top"], dtype=np.uint8).copy() if dispatch_count == 0 else None
    pre_state = np.asarray(obs["agent_pos"], dtype=np.float32).copy() if dispatch_count == 0 else None
    pre_integration_hash = _mujoco_state_sha256(physics.data) if dispatch_count == 0 else ""
    contact_image = None
    contact_state = None
    contact_integration_hash = ""
    geom_ids = geom_ids_for(physics)
    model_ptr = getattr(physics.model, "ptr", physics.model)
    data_ptr = getattr(physics.data, "ptr", physics.data)
    camera_id = mujoco.mj_name2id(model_ptr, mujoco.mjtObj.mjOBJ_CAMERA, "top")
    if camera_id < 0:
        raise RuntimeError("Top camera not found in ALOHA model")
    height, width = np.asarray(obs["pixels"]["top"]).shape[:2]
    pre_projection = None
    pre_robot_boxes = []
    if dispatch_count == 0:
        pre_projection = projected_roi(model_ptr, data_ptr, geom_ids, camera_id, width, height)
        pre_robot_boxes = robot_pixel_boxes(model_ptr, data_ptr, camera_id, width, height)
    first_live_contact = None
    for step, action in enumerate(actions[:contact_step], start=1):
        if replay._max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), states[step - 1]) > STATE_TOLERANCE:
            raise RuntimeError(f"Saved pre-action state mismatch at {model_name}/{selection['initial_state_id']}/{step}")
        obs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        if replay._max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), next_states[step - 1]) > STATE_TOLERANCE:
            raise RuntimeError(f"Saved post-action state mismatch at {model_name}/{selection['initial_state_id']}/{step}")
        if int(reward) != int(rewards[step - 1]):
            raise RuntimeError(f"Saved reward mismatch at {model_name}/{selection['initial_state_id']}/{step}")
        live_contacts = replay._contact_snapshot(model_ptr, data_ptr, mujoco, geom_ids)
        if live_contacts["donor_cube_contact_any"] and first_live_contact is None:
            first_live_contact = step
        if step == dispatch_count:
            pre_image = np.asarray(obs["pixels"]["top"], dtype=np.uint8).copy()
            pre_state = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            pre_integration_hash = _mujoco_state_sha256(physics.data)
            pre_projection = projected_roi(model_ptr, data_ptr, geom_ids, camera_id, width, height)
            pre_robot_boxes = robot_pixel_boxes(model_ptr, data_ptr, camera_id, width, height)
        if terminated or truncated:
            raise RuntimeError(f"Saved episode ended before first-contact frame at step {step}")
    contact_image = np.asarray(obs["pixels"]["top"], dtype=np.uint8).copy()
    contact_state = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
    contact_integration_hash = _mujoco_state_sha256(physics.data)
    physical = replay._contact_snapshot(model_ptr, data_ptr, mujoco, geom_ids)
    pose = replay._pose_snapshot(model_ptr, data_ptr, mujoco, geom_ids,
                                 {side: mujoco.mj_name2id(model_ptr, mujoco.mjtObj.mjOBJ_BODY, name)
                                  for side, name in replay.TOOL_BODY_NAMES.items()})
    contact_projection = projected_roi(model_ptr, data_ptr, geom_ids, camera_id, width, height)
    contact_robot_boxes = robot_pixel_boxes(model_ptr, data_ptr, camera_id, width, height)
    recorded = source_physical_record(step_rows, int(selection["training_seed"]),
                                      int(selection["initial_state_id"]), model_name, contact_step)
    saved_left = int(recorded["post_donor_left_cube_contact_count"])
    saved_right = int(recorded["post_donor_right_cube_contact_count"])
    saved_table = int(recorded["post_cube_table_contact_count"])
    if (int(physical["donor_left_cube_contact_count"]) != saved_left
            or int(physical["donor_right_cube_contact_count"]) != saved_right
            or int(physical["cube_table_contact_count"]) != saved_table):
        raise RuntimeError(f"Live MuJoCo contact predicate disagrees with saved physics log at {model_name}/{contact_step}")
    if not physical["donor_cube_contact_any"] or not physical["cube_table_contact"]:
        raise ValueError(f"Selected contact frame is not donor touch while cube is on table: {model_name}/{contact_step}")
    if first_live_contact != contact_step:
        raise ValueError(f"Saved first-contact event is not first in the replay: {model_name}/{contact_step}, first={first_live_contact}")
    if float(pose["cube_bottom_clearance_m"]) >= 0.020:
        raise ValueError(f"Contact frame already exceeds 2 cm clearance: {model_name}/{contact_step}")
    if recorded["table_contact_seen_before_action"] != "True":
        raise ValueError(f"Table contact had not occurred before first donor touch: {model_name}/{contact_step}")
    if pre_image is None or pre_state is None:
        raise RuntimeError("Pre-contact dispatch input was not captured")
    if dispatch_count + 8 > len(actions):
        raise ValueError(f"No full executed 8-action prefix at dispatch: {model_name}/{dispatch_count}")
    pre_step_row = source_physical_record(step_rows, int(selection["training_seed"]),
                                          int(selection["initial_state_id"]), model_name,
                                          max(1, dispatch_count)) if dispatch_count else None
    return {
        "trace": trace,
        "pre_image": pre_image,
        "contact_image": contact_image,
        "pre_state": pre_state,
        "contact_state": contact_state,
        "pre_integration_hash": pre_integration_hash,
        "contact_integration_hash": contact_integration_hash,
        "pre_projection": pre_projection,
        "contact_projection": contact_projection,
        "pre_robot_boxes": pre_robot_boxes,
        "contact_robot_boxes": contact_robot_boxes,
        "contact_physical": physical,
        "contact_pose": pose,
        "contact_physics_log": recorded,
        "dispatch_count": dispatch_count,
        "contact_step": contact_step,
        "pre_saved_actions8": actions[dispatch_count:dispatch_count + 8].copy(),
        "pre_saved_action_sha256": array_sha(actions[dispatch_count:dispatch_count + 8]),
        "pre_action_state_sha256": array_sha(states[dispatch_count]),
        "pre_action_source_state_sha256": array_sha(pre_state),
        "pre_step_physics_log": pre_step_row,
        "trace_meta": {key: trace[key] for key in ("trace_path", "trace_sha256", "result_path", "result_sha256", "episode_index")},
    }


def safe_key(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-resets", type=int, default=None,
                        help="debug-only cap, applied in frozen selection order")
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    physics_manifest, physical_analysis_manifest, checkpoint_files = validate_locked_sources()
    selection_rows = read_csv(SELECTION)
    metrics_rows = read_csv(METRICS)
    step_rows = read_step_log(STEP_LOG)
    if len(selection_rows) != 40 or len({row["initial_state_id"] for row in selection_rows}) != 40:
        raise ValueError("Expected the locked 40-reset matched benchmark cohort")
    if {row["cohort_group_s10_by560"] for row in selection_rows} != set(GROUPS):
        raise ValueError("The source cohort does not contain the four locked pickup outcome groups")
    expected_group_split_counts = {(group, split): 5
                                   for group in GROUPS for split in ("development", "pattern_check")}
    observed_group_split_counts = {}
    for row in selection_rows:
        key = (row["cohort_group_s10_by560"], row["split"])
        observed_group_split_counts[key] = observed_group_split_counts.get(key, 0) + 1
    if observed_group_split_counts != expected_group_split_counts:
        raise ValueError(f"Unexpected split/group counts in locked cohort: {observed_group_split_counts}")
    case_keys = [(int(row["training_seed"]), int(row["initial_state_id"])) for row in selection_rows]
    if len(case_keys) != len(set(case_keys)):
        raise ValueError("The locked selection contains duplicate seed/reset keys")
    if args.max_resets is not None:
        if args.max_resets < 1:
            raise ValueError("--max-resets must be positive")
        selection_rows = selection_rows[:args.max_resets]

    metric_by = {(int(row["training_seed"]), int(row["reset_id"]), row["backbone"]): row
                 for row in metrics_rows}
    cfg = get_config("aloha", "exp05")
    env = gym.make(cfg.env_id, obs_type="pixels_agent_pos", max_episode_steps=cfg.sim_max_steps,
                   disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    arrays: dict[str, np.ndarray] = {}
    metadata_rows: list[dict] = []
    case_index = []
    projection_receipt = {}
    try:
        for selection in selection_rows:
            seed, reset_id = int(selection["training_seed"]), int(selection["initial_state_id"])
            group = selection["cohort_group_s10_by560"]
            for model_name in MODELS:
                metric = metric_by[(seed, reset_id, model_name)]
                checkpoint = checkpoint_files[f"{model_name}/seed_{seed}"]
                contact_text = metric["first_any_donor_finger_contact_step"]
                status = "excluded_no_donor_contact"
                if contact_text:
                    contact_step = int(contact_text)
                    log_row = source_physical_record(step_rows, seed, reset_id, model_name, contact_step)
                    prior_table_step = metric["first_table_contact_step"]
                    if (not prior_table_step or int(prior_table_step) > contact_step
                            or int(log_row["post_cube_table_contact_count"]) <= 0
                            or float(log_row["post_cube_bottom_clearance_m"]) >= 0.020):
                        status = "excluded_contact_not_seated_on_table"
                    else:
                        status = "eligible"
                if status != "eligible":
                    metadata_rows.append({
                        "case_id": f"s{seed}_start{reset_id}_{safe_key(model_name)}",
                        "source_policy": model_name, "training_seed": seed,
                        "initial_state_id": reset_id, "selected_group": group,
                        "split": selection["split"],
                        "model_checkpoint_path": checkpoint["path"],
                        "model_checkpoint_sha256": checkpoint["sha256"],
                        "status": status, "first_any_donor_contact_step": contact_text,
                        "table_contact_at_first_touch": (log_row["post_cube_table_contact_count"]
                                                           if contact_text else ""),
                        "source_trace_path": metric.get("trace_path", ""),
                    })
                    continue

                row = model_row(selection, model_name)
                captured = capture_path(env, row, model_name, contact_step, step_rows)
                height, width = captured["pre_image"].shape[:2]
                pre_box, pre_projection = captured["pre_projection"]
                contact_box, contact_projection = captured["contact_projection"]
                roi = [min(pre_box[0], contact_box[0]), min(pre_box[1], contact_box[1]),
                       max(pre_box[2], contact_box[2]), max(pre_box[3], contact_box[3])]
                obstacles = [roi, *captured["pre_robot_boxes"], *captured["contact_robot_boxes"]]
                bg_box, bg_diff = matched_background(captured["pre_image"], captured["contact_image"],
                                                     roi, obstacles)
                key = safe_key(f"s{seed}_start{reset_id}_{model_name}")
                keys = {
                    "pre_image": f"pre_image_{key}",
                    "contact_image": f"contact_image_{key}",
                    "pre_state": f"pre_state_{key}",
                    "contact_state": f"contact_state_{key}",
                    "pre_saved_actions8": f"pre_saved_actions8_{key}",
                }
                for field, array_key in keys.items():
                    arrays[array_key] = captured[field]
                overlay_path = output / "overlays" / f"{key}.png"
                draw_pair(overlay_path, captured["pre_image"], captured["contact_image"],
                          roi, bg_box, captured["dispatch_count"], contact_step)
                row_meta = {
                    "case_id": key,
                    "source_policy": model_name,
                    "training_seed": seed,
                    "initial_state_id": reset_id,
                    "selected_group": group,
                    "split": selection["split"],
                    "coverage_group": selection["coverage_group"],
                    "source_reset_state_sha256": selection["reset_state_sha256"],
                    "source_initial_image_sha256": selection["initial_observation_sha256"],
                    "source_trace_path": captured["trace_meta"]["trace_path"].relative_to(ROOT).as_posix(),
                    "source_trace_sha256": captured["trace_meta"]["trace_sha256"],
                    "source_result_path": captured["trace_meta"]["result_path"].relative_to(ROOT).as_posix(),
                    "source_result_sha256": captured["trace_meta"]["result_sha256"],
                    "source_trace_episode_index": captured["trace_meta"]["episode_index"],
                    "model_checkpoint_path": checkpoint["path"],
                    "model_checkpoint_sha256": checkpoint["sha256"],
                    "environment_seed": int(selection["environment_seed"]),
                    "policy_sampling_seed": int(selection["policy_sampling_seed"]),
                    "task_text": TASK_TEXT,
                    "pre_action_count": captured["dispatch_count"],
                    "pre_action_1based": captured["dispatch_count"] + 1,
                    "source_replan_index": captured["dispatch_count"] // 8,
                    "contact_action_1based": contact_step,
                    "contact_frame_origin": "archived saved-command replay after the first donor-finger contact action",
                    "contact_to_pre_dispatch_action_gap": contact_step - captured["dispatch_count"],
                    "contact_geom": "any named right donor finger geom touching red_box",
                    "cube_table_contact_count": int(captured["contact_physical"]["cube_table_contact_count"]),
                    "donor_left_cube_contact_count": int(captured["contact_physical"]["donor_left_cube_contact_count"]),
                    "donor_right_cube_contact_count": int(captured["contact_physical"]["donor_right_cube_contact_count"]),
                    "receiver_cube_contact_count": int(captured["contact_physical"]["receiver_cube_contact_count"]),
                    "cube_bottom_clearance_m": float(captured["contact_pose"]["cube_bottom_clearance_m"]),
                    "reward_at_contact": int(captured["contact_physics_log"]["saved_reward"]),
                    "pre_image_key": keys["pre_image"],
                    "contact_image_key": keys["contact_image"],
                    "pre_state_key": keys["pre_state"],
                    "contact_state_key": keys["contact_state"],
                    "pre_saved_executed_actions8_key": keys["pre_saved_actions8"],
                    "pre_state_sha256": array_sha(captured["pre_state"]),
                    "contact_state_sha256": array_sha(captured["contact_state"]),
                    "pre_integration_state_sha256": captured["pre_integration_hash"],
                    "contact_integration_state_sha256": captured["contact_integration_hash"],
                    "pre_image_array_sha256": array_sha(captured["pre_image"]),
                    "contact_image_array_sha256": array_sha(captured["contact_image"]),
                    "pre_saved_executed_actions8_sha256": captured["pre_saved_action_sha256"],
                    "pre_source_action_state_sha256": captured["pre_action_state_sha256"],
                    "pre_replayed_state_sha256": captured["pre_action_source_state_sha256"],
                    "replay_state_reward_parity": True,
                    "replay_initial_state_image_parity": True,
                    "live_contact_predicate_matches_saved_physics": True,
                    "roi_bbox_pre_xyxy_pixels": json.dumps(pre_box),
                    "roi_bbox_contact_xyxy_pixels": json.dumps(contact_box),
                    "roi_bbox_union_xyxy_pixels": json.dumps(roi),
                    "roi_projection_pre": json.dumps(pre_projection, separators=(",", ":")),
                    "roi_projection_contact": json.dumps(contact_projection, separators=(",", ":")),
                    "background_bbox_xyxy_pixels": json.dumps(bg_box),
                    "background_same_size_as_roi": ((bg_box[2] - bg_box[0]) == (roi[2] - roi[0])
                                                      and (bg_box[3] - bg_box[1]) == (roi[3] - roi[1])),
                    "background_pre_contact_mean_abs_rgb_change": bg_diff,
                    "background_region": "stable source pixels inside visible top-camera work area and outside projected robot geometry and cube/gripper ROI",
                    "projected_robot_geom_bbox_count": len(captured["pre_robot_boxes"]) + len(captured["contact_robot_boxes"]),
                    "overlay_path": overlay_path.relative_to(ROOT).as_posix(),
                    "overlay_sha256": sha256_file(overlay_path),
                    "status": "eligible",
                }
                metadata_rows.append(row_meta)
                projection_receipt[key] = {
                    "source_frame_size": [width, height],
                    "roi_bbox_pre_xyxy_pixels": pre_box,
                    "roi_bbox_contact_xyxy_pixels": contact_box,
                    "roi_bbox_union_xyxy_pixels": roi,
                    "background_bbox_xyxy_pixels": bg_box,
                    "overlay_path": row_meta["overlay_path"],
                    "overlay_sha256": row_meta["overlay_sha256"],
                }
                case_index.append(key)
                print(f"[{group}] {model_name} s{seed}/start{reset_id} contact={contact_step} dispatch={captured['dispatch_count']}", flush=True)
    finally:
        env.close()

    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / "temporal_patch_inputs.npz"
    np.savez_compressed(archive_path, **arrays)
    metadata_path = output / "observation_inputs.csv"
    fieldnames = list(dict.fromkeys(field for row in metadata_rows for field in row))
    with metadata_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metadata_rows)
    manifest = {
        "schema": "aloha_temporal_feature_patch_inputs_v1",
        "status": "complete" if args.max_resets is None else "smoke",
        "cohort": ("locked 40-reset matched benchmark cohort; both original saved benchmark trajectories"
                   if args.max_resets is None else "smoke subset of the locked 40-reset cohort"),
        "selected_reset_count": len(selection_rows),
        "selection_split_group_counts": {f"{group}/{split}": count
                                         for (group, split), count in sorted(observed_group_split_counts.items())},
        "eligible_model_trajectory_count": len(case_index),
        "eligible_by_group_and_model": {
            group: {model: sum(row.get("status") == "eligible" and row.get("selected_group") == group
                               and row.get("source_policy") == model for row in metadata_rows)
                    for model in MODELS}
            for group in GROUPS
        },
        "eligible_unique_reset_count_by_group": {
            group: len({row["initial_state_id"] for row in metadata_rows
                        if row.get("status") == "eligible" and row.get("selected_group") == group})
            for group in GROUPS
        },
        "eligible_by_split_group_and_model": {
            f"{split}/{group}": {model: sum(row.get("status") == "eligible"
                                             and row.get("selected_group") == group
                                             and row.get("split") == split
                                             and row.get("source_policy") == model
                                             for row in metadata_rows)
                                   for model in MODELS}
            for split in ("development", "pattern_check") for group in GROUPS
        },
        "training_performed": False,
        "policy_inference_performed": False,
        "new_policy_action_executed": False,
        "simulator_work": "replayed saved benchmark actions from original reset through first donor-finger contact to render the two observations; verified every saved robot state and reward",
        "frame_definition": {
            "pre": "actual policy dispatch observation after 0, 8, 16, ... saved actions and before the first donor-finger contact action",
            "contact": "rendered observation immediately after the first donor-finger contact action in the saved path, while red_box is still touching table and bottom clearance is below 2 cm",
            "temporal_patch": "copy feature vectors for the spatial token ROI from contact frame into the pre-dispatch feature tensor, keeping pre-dispatch state/text/other tokens fixed",
        },
        "source_files": {
            "producer_script": {"path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
                                "sha256": sha256_file(Path(__file__).resolve())},
            "selection_csv": {"path": SELECTION.relative_to(ROOT).as_posix(), "sha256": sha256_file(SELECTION)},
            "metrics_csv": {"path": METRICS.relative_to(ROOT).as_posix(), "sha256": sha256_file(METRICS)},
            "physics_step_log": {"path": STEP_LOG.relative_to(ROOT).as_posix(), "sha256": sha256_file(STEP_LOG)},
            "physics_manifest": {"path": PHYSICS_MANIFEST.relative_to(ROOT).as_posix(), "sha256": sha256_file(PHYSICS_MANIFEST)},
            "physical_analysis_manifest": {"path": PHYSICAL_ANALYSIS_MANIFEST.relative_to(ROOT).as_posix(),
                                           "sha256": sha256_file(PHYSICAL_ANALYSIS_MANIFEST)},
            "feature_trace_lock": {"path": FEATURE_TRACE_LOCK.relative_to(ROOT).as_posix(),
                                   "sha256": sha256_file(FEATURE_TRACE_LOCK)},
        },
        "checkpoint_files": checkpoint_files,
        "files": {
            "temporal_patch_inputs.npz": {"sha256": sha256_file(archive_path), "array_count": len(arrays)},
            "observation_inputs.csv": {"sha256": sha256_file(metadata_path), "rows": len(metadata_rows)},
            "overlays": projection_receipt,
        },
        "roi_definition": "Projected union of the red_box and two right donor finger geom size bounds at the pre-dispatch and first-contact states, with a 14-pixel border. This defines a coarse spatial patch, not exact object segmentation.",
        "important_saved_data_limit": "The original evaluation trajectory archive stores executed per-step actions, not the full predicted 16-action chunk. The CSV and NPZ therefore retain the eight executed source actions at each pre dispatch. The native 16-action prediction must be reconstructed from the locked checkpoint and recorded policy sampling seed/replan index, then checked against this saved eight-action prefix.",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eligible_model_trajectory_count": manifest["eligible_model_trajectory_count"],
                      "eligible_by_group_and_model": manifest["eligible_by_group_and_model"],
                      "input_archive_sha256": manifest["files"]["temporal_patch_inputs.npz"]["sha256"],
                      "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
