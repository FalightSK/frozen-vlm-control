"""Render matched ALOHA frames from saved commands at contact and lift events.

This replays archived actions and checks initial hashes, every agent-state
transition, every reward, and the source event trace. It performs no policy
inference and writes event images for a deterministic, outcome-selected sample.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "glfw")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import gym_aloha  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
from scripts.analysis import replay_aloha_matched_trajectory_physics as replay

SELECTION = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/selection/selected_40.csv"
METRICS = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physical_analysis/physical_path_metrics.csv"
STEP_LOG = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physics/physics_per_step.csv.gz"
OUTPUT = ROOT / "docs/analysis/aloha_sustained_pickup/event_frames"
GROUPS = ("Both", "GR00T only", "Qwen only", "Neither")
MODELS = ("GR00T", "Qwen")
DISPLAY_CROP = (95, 385, 0, 640)


def camera_crop(frame: np.ndarray) -> np.ndarray:
    top, bottom, left, right = DISPLAY_CROP
    if frame.shape != (480, 640, 3):
        raise ValueError(f"Unexpected camera image dimensions: {frame.shape}")
    return frame[top:bottom, left:right]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_step_log(path: Path) -> dict[tuple[int, int, str, int], dict[str, str]]:
    with gzip.open(path, "rt", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {
        (int(row["training_seed"]), int(row["initial_state_id"]), row["backbone"],
         int(row["action_step_1based"])): row
        for row in rows
    }
    if len(keyed) != len(rows):
        raise ValueError("Duplicate rows in saved physics per-step log")
    return keyed


def bool_value(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"Unexpected boolean value: {value!r}")
    return value == "True"


def select_cases(selection: list[dict[str, str]],
                 metrics: list[dict[str, str]],
                 step_log_rows: dict[tuple[int, int, str, int], dict[str, str]]) -> list[dict[str, str]]:
    metric_by = {
        (int(row["training_seed"]), int(row["reset_id"]), row["backbone"]): row
        for row in metrics
    }
    if len(metric_by) != len(metrics):
        raise ValueError("Duplicate rows in saved path metrics")

    cases = []
    for group in GROUPS:
        candidates = sorted(
            (row for row in selection if row["cohort_group_s10_by560"] == group.replace(" ", "_")),
            key=lambda row: (int(row["training_seed"]), int(row["initial_state_id"])),
        )
        for row in candidates:
            seed, reset_id = int(row["training_seed"]), int(row["initial_state_id"])
            pair = {model: metric_by[seed, reset_id, model] for model in MODELS}
            steps = {
                model: int(pair[model]["steps_observed"])
                for model in MODELS
            }
            contacts = {
                model: int(pair[model]["first_any_donor_finger_contact_step"])
                if pair[model]["first_any_donor_finger_contact_step"] else None
                for model in MODELS
            }
            scored_contacts = {
                model: int(pair[model]["first_R2_step"])
                if pair[model]["first_R2_step"] else None
                for model in MODELS
            }
            lifts = {
                model: int(pair[model]["first_contact_supported_lift_step"])
                if pair[model]["first_contact_supported_lift_step"] else None
                for model in MODELS
            }
            if min(steps.values()) < 2 or not any(contacts.values()):
                continue
            if group == "Both":
                eligible = all(lifts.values())
            elif group == "GR00T only":
                eligible = lifts["GR00T"] and contacts["Qwen"] and not lifts["Qwen"]
            elif group == "Qwen only":
                eligible = lifts["Qwen"] and contacts["GR00T"] and not lifts["GR00T"]
            else:
                eligible = all(contacts.values()) and not any(lifts.values())
            if eligible:
                contact_step = min(step for step in contacts.values() if step is not None)
                common_end = min(steps.values())
                lift_step = min(step for step in lifts.values() if step is not None) if any(lifts.values()) else common_end
                if not (1 < contact_step <= common_end and contact_step <= lift_step <= common_end):
                    continue
                for model in MODELS:
                    first_contact = contacts[model]
                    if first_contact is not None:
                        logged = step_log_rows[seed, reset_id, model, first_contact]
                        if not (int(logged["post_donor_left_cube_contact_count"]) +
                                int(logged["post_donor_right_cube_contact_count"])):
                            raise ValueError(f"Contact metric does not match saved geom contacts: {group}/{seed}/{reset_id}/{model}")
                for model in MODELS:
                    prior = step_log_rows[seed, reset_id, model, contact_step - 1]
                    at_contact = step_log_rows[seed, reset_id, model, contact_step]
                    prior_contact = (int(prior["post_donor_left_cube_contact_count"]) +
                                     int(prior["post_donor_right_cube_contact_count"]))
                    anchor_contact = (int(at_contact["post_donor_left_cube_contact_count"]) +
                                      int(at_contact["post_donor_right_cube_contact_count"]))
                    if prior_contact or not any(
                            int(step_log_rows[seed, reset_id, other, contact_step][f"post_donor_{side}_cube_contact_count"])
                            for other in MODELS for side in ("left", "right")):
                        raise ValueError(f"Shared donor-contact anchor is inconsistent: {group}/{seed}/{reset_id}/{model}")
                    if anchor_contact and contacts[model] != contact_step:
                        raise ValueError(f"Contact time differs from saved per-step trace: {group}/{seed}/{reset_id}/{model}")
                cases.append({
                    "group": group,
                    "training_seed": str(seed),
                    "reset_id": str(reset_id),
                    "selection_row": row,
                    "path_metrics": pair,
                    "finger_contact_steps": contacts,
                    "first_R2_steps": scored_contacts,
                    "contact_step": contact_step,
                    "precontact_step": contact_step - 1,
                    "lift_or_end_step": lift_step,
                    "common_end_step": common_end,
                    "lift_observed": bool(any(lifts.values())),
                    "S10_GR00T": row["groot_s10_action_by560"],
                    "S10_Qwen": row["qwen_s10_action_by560"],
                    "R4_GR00T": row["groot_r4_action_by560"],
                    "R4_Qwen": row["qwen_r4_action_by560"],
                })
                break
        else:
            raise ValueError(f"No suitable matched saved-command example for {group}")
    return cases


def capture_path(env, selected: dict[str, str], model_name: str,
                 capture_steps: set[int]) -> tuple[dict[int, np.ndarray], dict[int, dict]]:
    prefix, expected_model = replay.MODEL_FILES[model_name]
    source = replay._trace_for(selected, prefix, expected_model)
    actions = source["actions"]
    states = source["states"]
    next_states = source["next_states"]
    rewards = source["rewards"]
    if max(capture_steps) > len(actions):
        raise ValueError(f"Requested capture exceeds saved trace for {model_name}/{selected['initial_state_id']}")

    obs, _ = env.reset(seed=int(selected["environment_seed"]))
    physics = env.unwrapped._env.physics
    if _mujoco_state_sha256(physics.data) != selected["reset_state_sha256"]:
        raise RuntimeError(f"Initial simulator state mismatch for {model_name}/{selected['initial_state_id']}")
    initial_frame = np.asarray(obs["pixels"]["top"], dtype=np.uint8).copy()
    if _observation_image_sha256(initial_frame) != selected["initial_observation_sha256"]:
        raise RuntimeError(f"Initial image mismatch for {model_name}/{selected['initial_state_id']}")
    if replay._max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), states[0]) > replay.STATE_TOLERANCE:
        raise RuntimeError(f"Initial robot state mismatch for {model_name}/{selected['initial_state_id']}")

    captures = {0: initial_frame} if 0 in capture_steps else {}
    checks: dict[int, dict] = {}
    for index, action in enumerate(actions[:max(capture_steps)], start=1):
        obs, reward, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        if replay._max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), next_states[index - 1]) > replay.STATE_TOLERANCE:
            raise RuntimeError(f"Robot state parity mismatch at {model_name}/{selected['initial_state_id']}/{index}")
        if int(reward) != int(rewards[index - 1]):
            raise RuntimeError(f"Reward mismatch at {model_name}/{selected['initial_state_id']}/{index}")
        if index in capture_steps:
            row = STEP_LOG_ROWS[int(selected["training_seed"]), int(selected["initial_state_id"]), model_name, index]
            if not bool_value(row["reward_exact_match"]):
                raise RuntimeError(f"Saved physical log marks reward mismatch at {model_name}/{index}")
            actual_hash = _mujoco_state_sha256(physics.data)
            if row.get("post_cube_x_m") and not np.allclose(
                    np.asarray(physics.data.geom_xpos[physics.model.geom("red_box").id], dtype=np.float64),
                    np.array([float(row["post_cube_x_m"]), float(row["post_cube_y_m"]), float(row["post_cube_z_m"])]),
                    rtol=0, atol=1e-6):
                raise RuntimeError(f"Cube position differs from parity-checked physics log at {model_name}/{index}")
            frame = np.asarray(obs["pixels"]["top"], dtype=np.uint8).copy()
            captures[index] = frame
            checks[index] = {
                "integration_state_sha256": actual_hash,
                "archive_reward": int(rewards[index - 1]),
                "archive_agent_state_max_abs_error": float(
                    replay._max_abs_diff(np.asarray(obs["agent_pos"], dtype=np.float32), next_states[index - 1])),
                "any_donor_finger_contact": bool(
                    int(row["post_donor_left_cube_contact_count"]) +
                    int(row["post_donor_right_cube_contact_count"])),
                "left_donor_finger_contact": int(row["post_donor_left_cube_contact_count"]) > 0,
                "right_donor_finger_contact": int(row["post_donor_right_cube_contact_count"]) > 0,
                "cube_table_contact": int(row["post_cube_table_contact_count"]) > 0,
                "exact_R2_contact": bool_value(row["post_exact_R2_named_donor_contact_off_table"]),
                "supported_lift": bool_value(row["first_post_table_contact_lift_2cm_with_named_donor_contact"]),
                "cube_xyz_m": [float(value) for value in physics.data.geom_xpos[physics.model.geom("red_box").id]],
                "frame_sha256": hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest(),
            }
        if terminated or truncated:
            if index < max(capture_steps):
                raise RuntimeError(f"Saved path ended before capture at {model_name}/{index}")
            break
    if set(captures) != capture_steps:
        raise RuntimeError(f"Missing image frames for {model_name}: {sorted(capture_steps - set(captures))}")
    return captures, checks


def draw_case(path: Path, case: dict, frames: dict[str, dict[int, np.ndarray]],
              checks: dict[str, dict[int, dict]]) -> None:
    contact_step = case["contact_step"]
    progress_step = case["lift_or_end_step"]
    precontact_step = case["precontact_step"]
    anchors = (0, precontact_step, contact_step, progress_step)
    titles = ("Shared reset · action 0",
              f"Before first donor contact · action {precontact_step}",
              f"First donor-finger contact · action {contact_step}",
              (f"First supported lift · action {progress_step}" if case["lift_observed"]
               else f"No supported lift by shared horizon · action {progress_step}"))
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 5.8), layout="constrained")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=11)
    for row_index, model in enumerate(MODELS):
        s10 = case[f"S10_{model}"] or "none by 560"
        r4 = case[f"R4_{model}"] or "none by 560"
        first_finger = case["finger_contact_steps"][model] or "none in trace"
        first_r2 = case["first_R2_steps"][model] or "none in trace"
        axes[row_index, 0].set_ylabel(
            f"{model}\nFinger: {first_finger} · R2: {first_r2}\nS10: {s10} · R4: {r4}",
            fontsize=9, weight="bold",
        )
        for column, step in enumerate(anchors):
            axis = axes[row_index, column]
            axis.imshow(camera_crop(frames[model][step]))
            axis.set_xticks([])
            axis.set_yticks([])
            if step == 0:
                note = "Before any action"
            else:
                record = checks[model][step]
                note = (f"Finger contact: {'yes' if record['any_donor_finger_contact'] else 'no'}  ·  "
                        f"table contact: {'yes' if record['cube_table_contact'] else 'no'}\n"
                        f"Scored R2: {'yes' if record['exact_R2_contact'] else 'no'}  ·  "
                        f"2 cm lift: {'yes' if record['supported_lift'] else 'no'}")
            axis.text(0.02, 0.02, note, color="white", fontsize=9,
                      transform=axis.transAxes, ha="left", va="bottom",
                      bbox={"facecolor": "black", "alpha": 0.76, "pad": 3, "edgecolor": "none"})
    fig.suptitle(
        f"{case['group']} · seed {case['training_seed']} · reset {case['reset_id']} "
        f"· equal action steps for both policies",
        fontsize=14,
    )
    temporary = path.with_name(path.stem + ".tmp.png")
    fig.savefig(temporary, dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)
    os.replace(temporary, path)


def draw_all_groups(path: Path, rendered_cases: list[tuple[dict, dict[str, dict[int, np.ndarray]],
                                                           dict[str, dict[int, dict]]]]) -> None:
    fig, axes = plt.subplots(8, 4, figsize=(20, 16.5), layout="constrained")
    titles = ("Reset image", "Immediately before first donor contact",
              "First donor-finger contact", "First supported lift or shared trace end")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=12)
    for case_index, (case, frames, checks) in enumerate(rendered_cases):
        steps = (0, case["precontact_step"], case["contact_step"], case["lift_or_end_step"])
        for policy_index, model in enumerate(MODELS):
            row_index = case_index * 2 + policy_index
            axes[row_index, 0].set_ylabel(
                f"{case['group']}\nseed {case['training_seed']} reset {case['reset_id']}\n"
                f"{model}\nFinger {case['finger_contact_steps'][model] or 'none'} · "
                f"R2 {case['first_R2_steps'][model] or 'none'} · "
                f"S10 {case[f'S10_{model}'] or 'none'} · R4 {case[f'R4_{model}'] or 'none'}",
                fontsize=8,
            )
            for column, step in enumerate(steps):
                axis = axes[row_index, column]
                axis.imshow(camera_crop(frames[model][step]))
                axis.set_xticks([])
                axis.set_yticks([])
                if step:
                    record = checks[model][step]
                    note = (f"action {step} · finger {int(record['any_donor_finger_contact'])} · "
                            f"table {int(record['cube_table_contact'])} · R2 {int(record['exact_R2_contact'])} · "
                            f"lift {int(record['supported_lift'])}")
                    axis.text(0.02, 0.02, note, color="white", fontsize=7,
                              transform=axis.transAxes, ha="left", va="bottom",
                              bbox={"facecolor": "black", "alpha": 0.76, "pad": 2, "edgecolor": "none"})
    fig.suptitle("Archived ALOHA actions replayed at matched elapsed steps · state and reward parity checked",
                 fontsize=15)
    temporary = path.with_name(path.stem + ".tmp.png")
    fig.savefig(temporary, dpi=120, format="png", bbox_inches="tight")
    plt.close(fig)
    os.replace(temporary, path)


def write_readme(path: Path, cases: list[dict]) -> None:
    rows = []
    for case in cases:
        def event_pair(key: str) -> str:
            values = case[key]
            return " / ".join(str(values[model]) if values[model] is not None else "none in trace"
                              for model in MODELS)
        rows.append(
            f"| {case['group']} | {case['training_seed']} / {case['reset_id']} | "
            f"{event_pair('finger_contact_steps')} | {event_pair('first_R2_steps')} | "
            f"{case['precontact_step']} / {case['contact_step']} / {case['lift_or_end_step']} | "
            f"{case['S10_GR00T'] or 'none'} / {case['S10_Qwen'] or 'none'} | "
            f"{case['R4_GR00T'] or 'none'} / {case['R4_Qwen'] or 'none'} |"
        )
    body = """# Matched ALOHA contact and lift frames

These images replay the saved benchmark action sequences for one outcome-selected reset in each sustained-pickup group. The samples illustrate trajectories. They do not estimate group success rates.

Every row compares GR00T and Qwen from the same reset at the same absolute action counts. The columns show the reset image, the action immediately before the earliest donor-finger contact in either policy, the first such contact, and the first supported 2 cm lift in either policy. For Neither, the last column shows the end of the shorter shared saved trace. The labels distinguish any exact donor-finger geom contact (which may be while the cube touches the table), the designated-finger off-table R2 event, supported lift, original S10 action and official R4 action.

| S10 group | Seed / reset | First finger contact action, GR00T / Qwen | First scored R2 action, GR00T / Qwen | Shared precontact / contact / lift-or-end actions | Original S10 action, GR00T / Qwen | Official R4 action, GR00T / Qwen |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + """

## Images

- [All four groups](all_groups.png)
""" + "\n".join(
        f"- [{case['group']}, seed {case['training_seed']}, reset {case['reset_id']}]"
        f"({Path(case['figure_path']).name})"
        for case in cases
    ) + """

## Replay checks

The renderer uses archived action arrays only. It verifies each reset's full simulator-state hash and initial-image hash, checks every replayed robot state against the saved next state, checks rewards at every action, and compares event-step cube position to the saved physics replay. It performs no policy inference, training, or newly chosen policy actions. A frame replay demonstrates the saved path. It does not establish that the policy would reproduce that path under a fresh inference run.

Reproduce with python scripts/analysis/render_aloha_sustained_pickup_events.py in the project's vla environment. Inputs and output hashes are in manifest.json.
"""
    path.write_text(body, encoding="utf-8")


def main() -> None:
    global STEP_LOG_ROWS
    for path in (SELECTION, METRICS, STEP_LOG):
        if not path.is_file():
            raise FileNotFoundError(path)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection = read_csv(SELECTION)
    metrics = read_csv(METRICS)
    STEP_LOG_ROWS = read_step_log(STEP_LOG)
    cases = select_cases(selection, metrics, STEP_LOG_ROWS)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    outputs = []
    rendered_cases = []
    try:
        for case in cases:
            selected = case["selection_row"]
            if int(selected["groot_trace_steps"]) < case["lift_or_end_step"] or int(selected["qwen_trace_steps"]) < case["lift_or_end_step"]:
                raise ValueError("Selected example lacks common trace coverage at the matched action step")
            capture_steps = {0, case["precontact_step"], case["contact_step"], case["lift_or_end_step"]}
            all_frames: dict[str, dict[int, np.ndarray]] = {}
            all_checks: dict[str, dict[int, dict]] = {}
            for model in MODELS:
                frame_map, check_map = capture_path(env, selected, model, capture_steps)
                all_frames[model], all_checks[model] = frame_map, check_map
            if not np.array_equal(all_frames["GR00T"][0], all_frames["Qwen"][0]):
                raise RuntimeError("Matched policy reset images differ")
            for model in MODELS:
                first_contact = case["path_metrics"][model]["first_any_donor_finger_contact_step"]
                if first_contact and int(first_contact) == case["contact_step"]:
                    observed = all_checks[model][case["contact_step"]]["any_donor_finger_contact"]
                    if not observed:
                        raise RuntimeError(f"Saved first contact is absent in rendered replay: {model}/{case['reset_id']}")
                if case["lift_observed"] and case["path_metrics"][model]["first_contact_supported_lift_step"]:
                    if int(case["path_metrics"][model]["first_contact_supported_lift_step"]) == case["lift_or_end_step"]:
                        if not all_checks[model][case["lift_or_end_step"]]["supported_lift"]:
                            raise RuntimeError(f"Saved lift event is absent in rendered replay: {model}/{case['reset_id']}")
            slug = case["group"].lower().replace(" ", "_")
            figure_path = OUTPUT / f"{slug}_seed{case['training_seed']}_reset{case['reset_id']}.png"
            draw_case(figure_path, case, all_frames, all_checks)
            rendered_cases.append((case, all_frames, all_checks))
            case["figure_path"] = figure_path.relative_to(ROOT).as_posix()
            case["source_trace_sha256"] = {
                model: selected[f"{'groot' if model == 'GR00T' else 'qwen'}_trace_sha256"] for model in MODELS
            }
            case["frame_checks"] = {
                model: {str(step): all_checks[model].get(step) for step in sorted(capture_steps) if step}
                for model in MODELS
            }
            outputs.append(case)
        draw_all_groups(OUTPUT / "all_groups.png", rendered_cases)
    finally:
        env.close()

    manifest = {
        "purpose": "Render matched event frames by replaying archived ALOHA commands only.",
        "policy_inference": False,
        "training": False,
        "new_policy_actions": False,
        "selection_sha256": sha256_file(SELECTION),
        "path_metrics_sha256": sha256_file(METRICS),
        "physics_step_log_sha256": sha256_file(STEP_LOG),
        "capture_timing": "Both policies are rendered at the same absolute action count for reset, one action before earliest physical donor-finger contact in either policy, that contact step, and the earliest supported lift in either policy; for Neither use the end of the shorter common saved trace.",
        "display_crop_pixels": {"top": DISPLAY_CROP[0], "bottom_exclusive": DISPLAY_CROP[1],
                                "left": DISPLAY_CROP[2], "right_exclusive": DISPLAY_CROP[3]},
        "physical_lift_definition": "After prior cube-table contact, cube bottom at least 0.020 m above table, exact named right donor finger contact, and no current cube-table contact.",
        "selected_cases": [{
            key: value for key, value in case.items()
            if key not in ("selection_row", "path_metrics")
        } for case in outputs],
        "outputs": {
            **{case["figure_path"]: sha256_file(ROOT / case["figure_path"]) for case in outputs},
            "docs/analysis/aloha_sustained_pickup/event_frames/all_groups.png":
                sha256_file(OUTPUT / "all_groups.png"),
        },
    }
    readme_path = OUTPUT / "README.md"
    write_readme(readme_path, outputs)
    manifest["outputs"]["docs/analysis/aloha_sustained_pickup/event_frames/README.md"] = sha256_file(readme_path)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Rendered parity-checked event frames for {len(outputs)} matched starts in {OUTPUT}")


if __name__ == "__main__":
    main()
