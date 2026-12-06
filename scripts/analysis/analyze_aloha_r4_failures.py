"""Classify ALOHA R4 failures by replaying saved actions only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "analysis" / "aloha_r4_failures"
HANDOVER_DIR = ROOT / "docs" / "analysis" / "aloha_handover"
SEEDS = (3, 4, 5)
MODELS = (("GR00T", "exp05"), ("Qwen", "exp06"))
EXPECTED_BOTH_S10 = {3: 69, 4: 59, 5: 92}
EXPECTED_DISCORDANT = {3: 16, 4: 19, 5: 31}
EXPECTED_FAILURES = {"GR00T": 40, "Qwen": 78}
THRESHOLDS_CM = (1, 2, 4, 8)
PRIMARY_THRESHOLD_CM = 4  # one 4-cm cube width


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty output: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_check() -> None:
    assert [grid_bin(0.03, 0.0), grid_bin(0.42, 0.39)] == [1, 1]
    assert Counter(["both_R4", "GR00T_only_R4", "Qwen_only_R4", "neither_R4"])["neither_R4"] == 1
    assert 0.04 * 100 == 4.0
    assert clearance_cm(0.0, np.array([0.0, 0.0, 0.0, 0.08, 0.0, 0.0]), 2.0) == 8.0
    assert clearance_cm(-0.002, np.zeros(6), 2.0) == -0.2
    assert clearance_cm(2.0, np.zeros(6), 2.0) == 200.0


def grid_bin(value_m: float, origin_m: float) -> int:
    return int(np.floor((value_m - origin_m + 1e-9) / 0.03))


def source_paths(seed: int, model: str) -> tuple[Path, Path]:
    exp = dict(MODELS)[model]
    base = ROOT / "asset" / "durable" / "aloha"
    result = (base / "evaluation_results" / "aloha_progression_250_v1"
              / "415a08a2c6f2" / "aloha" / exp / f"seed_{seed:03d}" / "final_test.json")
    record = json.loads(result.read_text(encoding="utf-8"))
    trace = base / record["trajectory"]["path"]
    if (not trace.is_file() or trace.stat().st_size != record["trajectory"]["size_bytes"]
            or sha256(trace) != record["trajectory"]["sha256"]):
        raise ValueError(f"Saved-action trace hash mismatch: {trace}")
    return result, trace


def load_inputs():
    sys.path.insert(0, str(ROOT))
    from scripts.analysis import analyze_aloha_handover as handover

    event_rows, validation_rows, pair_rows, _ = handover.read_replay_tables()
    validations = {(r["training_seed"], r["initial_state_id"], r["backbone"]): r
                   for r in validation_rows}
    if len(validations) != 1200 or not all(r["replay_status"] == "passed" for r in validation_rows):
        raise ValueError("Prior full-cohort replay validation is incomplete")
    events = {(r["training_seed"], r["initial_state_id"], r["backbone"]): r
              for r in event_rows}
    if len(events) != 1200:
        raise ValueError("Prior full-cohort event coverage is incomplete")

    selected_pairs = [r for r in pair_rows if r["both_sustained_pickup_10"]]
    if len(selected_pairs) != sum(EXPECTED_BOTH_S10.values()):
        raise ValueError("Both-S10 pair count does not match the verified handover audit")
    discordant_counts = Counter()
    failures = []
    all_pair_keys = set()
    for pair in selected_pairs:
        seed, start = int(pair["training_seed"]), int(pair["initial_state_id"])
        all_pair_keys.add((seed, start))
        discordant = pair["paired_R4_outcome"] in ("GR00T_only_R4", "Qwen_only_R4")
        if discordant:
            discordant_counts[seed] += 1
        for model, other in (("GR00T", "Qwen"), ("Qwen", "GR00T")):
            event = events[(seed, start, model)]
            if not event["r4_observed"]:
                failures.append({
                    "training_seed": seed, "random_set": seed - 2,
                    "initial_state_id": start, "failed_model": model,
                    "paired_R4_outcome": pair["paired_R4_outcome"],
                    "discordant_pair": discordant,
                    "other_model": other,
                    "other_model_R4_success": events[(seed, start, other)]["r4_observed"],
                    "s10_confirmation_step": int(event["sustained_pickup_10_confirmation_step"]),
                    "steps_replayed": int(event["steps_replayed"]),
                })
    if discordant_counts != Counter(EXPECTED_DISCORDANT):
        raise ValueError(f"Unexpected discordant paired starts: {discordant_counts}")
    counts = Counter(r["failed_model"] for r in failures)
    if counts != Counter(EXPECTED_FAILURES) or len(failures) != 118:
        raise ValueError(f"Unexpected both-S10 failure counts: {counts}")
    return handover, events, validations, selected_pairs, failures, all_pair_keys


def training_cells() -> tuple[dict, Path]:
    path = ROOT / "docs" / "analysis" / "aloha_position" / "training_estimates.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["project_split"] == "training_demo"]
    counts = Counter()
    for row in rows:
        x, y = float(row["estimated_x_m"]), float(row["estimated_y_m"])
        if 0 <= x < 0.21 and 0.39 <= y < 0.60:
            counts[(grid_bin(x, 0.0), grid_bin(y, 0.39))] += 1
    if len(rows) != 45:
        raise ValueError(f"Expected 45 training-demo position estimates, found {len(rows)}")
    return counts, path


def coverage_for(x_m: float, y_m: float, counts: Counter) -> tuple[str, int | str]:
    if not (0 <= x_m < 0.21 and 0.39 <= y_m < 0.60):
        return "outside_estimated_grid", ""
    cell = (grid_bin(x_m, 0.0), grid_bin(y_m, 0.39))
    count = int(counts[cell])
    group = "0" if count == 0 else "1" if count == 1 else "2+"
    return group, count


def contacts_for(physics, model) -> tuple[bool, bool, bool]:
    contact_pairs = set()
    for contact in physics.data.contact[:physics.data.ncon]:
        a = physics.model.id2name(int(contact.geom1), "geom")
        b = physics.model.id2name(int(contact.geom2), "geom")
        contact_pairs.add((a, b))
        contact_pairs.add((b, a))
    cube = "red_box"
    receiver = (cube, "vx300s_left/10_left_gripper_finger") in contact_pairs
    table = (cube, "table") in contact_pairs
    source = (cube, "vx300s_right/10_right_gripper_finger") in contact_pairs
    return bool(receiver), bool(table), bool(source)


def clearance_cm(distance_m: float, fromto: np.ndarray, distmax_m: float) -> float:
    segment = float(np.linalg.norm(fromto[3:] - fromto[:3]))
    if distance_m < 0:
        return distance_m * 100.0
    if segment > 1e-8:
        return segment * 100.0
    return min(distance_m, distmax_m) * 100.0


def clearances_cm(mujoco, distance_model, distance_data, live_data,
                  cube_geom: int, receiver_geom: int) -> dict:
    endpoints = np.zeros(6, dtype=np.float64)
    distmax_m = 2.0  # greater than the full ALOHA workspace
    mujoco.mj_copyData(distance_data, distance_model, live_data.ptr)
    distance_m = float(mujoco.mj_geomDistance(
        distance_model, distance_data, cube_geom, receiver_geom, distmax_m, endpoints))
    segment_m = float(np.linalg.norm(endpoints[3:] - endpoints[:3]))
    return {"clearance_cm": clearance_cm(distance_m, endpoints, distmax_m),
            "distance_scalar_cm": distance_m * 100.0,
            "witness_segment_cm": segment_m * 100.0,
            "distance_zero_with_witness": bool(distance_m == 0.0 and segment_m > 1e-8)}


def replay_failures(failures: list[dict], validations: dict, coverage_counts: Counter,
                    events: dict) -> tuple[list[dict], list[dict]]:
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(ROOT))
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import mujoco
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256

    records, traces = {}, {}
    for seed in SEEDS:
        for model, _ in MODELS:
            result_path, trace_path = source_paths(seed, model)
            records[(seed, model)] = json.loads(result_path.read_text(encoding="utf-8"))
            traces[(seed, model)] = trace_path

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    physics, task = env.unwrapped._env.physics, env.unwrapped._env.task
    cube_geom = int(physics.model.name2id("red_box", "geom"))
    receiver_geom = int(physics.model.name2id("vx300s_left/10_left_gripper_finger", "geom"))
    distance_model = physics.model.copy().ptr
    distance_data = mujoco.MjData(distance_model)
    nativeccd_disable_mask = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    model_disableflags = int(distance_model.opt.disableflags)
    if model_disableflags != int(physics.model.opt.disableflags):
        raise ValueError("Distance-copy model changed MuJoCo collision flags")
    nativeccd_enabled = not bool(
        model_disableflags & nativeccd_disable_mask)
    original_get_observation, original_format = task.get_observation, env.unwrapped._format_raw_obs
    detail, distance_samples = [], []
    try:
        trace_archives = {}
        for seed, model in traces:
            trace_archives[(seed, model)] = np.load(traces[(seed, model)], allow_pickle=False)
        for index, candidate in enumerate(failures, start=1):
            seed, model, start = (candidate["training_seed"], candidate["failed_model"],
                                  candidate["initial_state_id"])
            record = records[(seed, model)]
            episode_index = next((i for i, ep in enumerate(record["episodes"])
                                  if int(ep["initial_state_id"]) == start), None)
            if episode_index is None:
                raise ValueError(f"Missing saved result episode: {seed}/{model}/{start}")
            episode = record["episodes"][episode_index]
            archive = trace_archives[(seed, model)]
            if int(archive["initial_state_ids"][episode_index]) != start:
                raise ValueError(f"Saved trace order mismatch: {seed}/{model}/{start}")
            prefix = f"ep{episode_index:04d}_"
            actions = np.asarray(archive[prefix + "action"], dtype=np.float32)
            states = np.asarray(archive[prefix + "state"], dtype=np.float32)
            next_states = np.asarray(archive[prefix + "next_state"], dtype=np.float32)
            rewards = np.asarray(archive[prefix + "reward"], dtype=np.int16)
            if len(actions) != candidate["steps_replayed"] or len(actions) != len(rewards):
                raise ValueError(f"Saved episode length mismatch: {seed}/{model}/{start}")

            task.get_observation = original_get_observation
            env.unwrapped._format_raw_obs = original_format
            obs, _ = env.reset(seed=int(episode["environment_seed"]))
            reset_ok = (_mujoco_state_sha256(physics.data) == episode["initial_state_sha256"]
                        and _observation_image_sha256(obs["pixels"]["top"])
                        == episode["initial_observation_sha256"])
            if (not reset_ok or not np.allclose(obs["agent_pos"], states[0], atol=1e-6, rtol=0)):
                raise ValueError(f"Saved reset parity failed: {seed}/{model}/{start}")
            initial_qpos = np.asarray(physics.data.qpos[-7:-4], dtype=np.float64)

            def state_only_observation(self, sim_physics):
                return {"qpos": self.get_qpos(sim_physics)}

            def state_only_format(self, raw):
                return {"agent_pos": raw["qpos"]}

            task.get_observation = state_only_observation.__get__(task)
            env.unwrapped._format_raw_obs = state_only_format.__get__(env.unwrapped)
            confirmation = candidate["s10_confirmation_step"]
            steps = []
            for step, action in enumerate(actions, start=1):
                if not np.allclose(obs["agent_pos"], states[step - 1], atol=1e-6, rtol=0):
                    raise ValueError(f"Pre-state mismatch: {seed}/{model}/{start}/{step}")
                obs, reward, _, _, _ = env.step(action)
                if (int(reward) != int(rewards[step - 1])
                        or not np.allclose(obs["agent_pos"], next_states[step - 1], atol=1e-6, rtol=0)):
                    raise ValueError(f"Saved action replay mismatch: {seed}/{model}/{start}/{step}")
                receiver, table, source = contacts_for(physics, mujoco)
                if receiver and not table:
                    raise ValueError(f"R4 contact found in recorded failure: {seed}/{model}/{start}/{step}")
                if step <= confirmation:
                    continue
                cube_xyz = np.asarray(physics.data.qpos[-7:-4], dtype=np.float64)
                distance = clearances_cm(mujoco, distance_model, distance_data, physics.data,
                                         cube_geom, receiver_geom) if not table else None
                steps.append({
                    "step": step, "receiver_contact": receiver, "table_contact": table,
                    "source_contact": source, **(distance or {}),
                    "cube_x_cm": float(cube_xyz[0] * 100),
                    "cube_y_cm": float(cube_xyz[1] * 100),
                })
                if distance:
                    distance_samples.append({"training_seed": seed, "initial_state_id": start,
                                             "failed_model": model, "step": step,
                                             "receiver_contact_exact": receiver,
                                             "cube_table_contact": table,
                                             "nativeccd_enabled": nativeccd_enabled,
                                             **distance})
            if not steps:
                raise ValueError(f"No post-S10 steps replayed: {seed}/{model}/{start}")
            off_table = [s for s in steps if not s["table_contact"]]
            if not off_table:
                raise ValueError(f"No off-table observation after S10: {seed}/{model}/{start}")
            if any(s["receiver_contact"] and not s["table_contact"] for s in steps):
                raise ValueError("Off-table receiver contact contradicts the recorded R4 failure")
            table_steps = [s["step"] for s in steps if s["table_contact"]]
            table_supported_receiver = [s["step"] for s in steps
                                        if s["receiver_contact"] and s["table_contact"]]
            min_clearance_cm = min(s["clearance_cm"] for s in off_table)
            closest = min(off_table, key=lambda s: s["clearance_cm"])
            final = steps[-1]
            coverage_group, training_cell_count = coverage_for(
                float(initial_qpos[0]), float(initial_qpos[1]), coverage_counts)
            result = dict(candidate)
            result.update({
                "episode_index": episode_index,
                "reset_state_hash_match": True,
                "saved_state_reward_parity": True,
                "cube_start_x_cm": round(float(initial_qpos[0] * 100), 4),
                "cube_start_y_cm": round(float(initial_qpos[1] * 100), 4),
                "training_demo_cell_count_3cm": training_cell_count,
                "training_coverage_group": coverage_group,
                "post_s10_table_recontact": bool(table_steps),
                "first_post_s10_table_contact_step": min(table_steps) if table_steps else "",
                "last_post_s10_table_contact_step": max(table_steps) if table_steps else "",
                "terminal_cube_table_contact": final["table_contact"],
                "terminal_cube_x_cm": round(final["cube_x_cm"], 4),
                "terminal_cube_y_cm": round(final["cube_y_cm"], 4),
                "receiver_contact_table_supported": bool(table_supported_receiver),
                "first_receiver_contact_table_supported_step": (
                    min(table_supported_receiver) if table_supported_receiver else ""),
                "off_table_observed_steps_after_s10": len(off_table),
                "minimum_off_table_receiver_surface_clearance_cm": round(min_clearance_cm, 8),
                "step_of_minimum_off_table_clearance": closest["step"],
                "api_scalar_at_minimum_clearance_cm": round(closest["distance_scalar_cm"], 8),
                "witness_segment_at_minimum_clearance_cm": round(closest["witness_segment_cm"], 8),
                "post_s10_zero_scalar_nonzero_witness_steps_n": sum(
                    s["distance_zero_with_witness"] for s in off_table),
                "nativeccd_enabled": nativeccd_enabled,
                "mujoco_model_disableflags": model_disableflags,
                "nativeccd_disable_mask": nativeccd_disable_mask,
            })
            for threshold in THRESHOLDS_CM:
                result[f"off_table_within_{threshold}cm"] = min_clearance_cm <= threshold
            result["primary_failure_pattern_4cm"] = (
                "post-S10 table recontact (overlap with approach flags)" if table_steps else
                "off-table near miss within one cube width" if min_clearance_cm <= PRIMARY_THRESHOLD_CM else
                "no off-table approach within one cube width")
            detail.append(result)
            if index % 20 == 0:
                print(f"replayed {index}/{len(failures)} saved failure paths", flush=True)

        # A saved R4 success is the positive-contact geometry control.
        control = next((r for r in events.values() if r["backbone"] == "GR00T"
                       and r["training_seed"] == 3 and r["r4_observed"]), None)
        if control is None:
            raise ValueError("No saved R4 success is available for geometry control")
        seed, model, start = int(control["training_seed"]), control["backbone"], int(control["initial_state_id"])
        episode_index = next(i for i, ep in enumerate(records[(seed, model)]["episodes"])
                             if int(ep["initial_state_id"]) == start)
        episode = records[(seed, model)]["episodes"][episode_index]
        archive = trace_archives[(seed, model)]
        prefix = f"ep{episode_index:04d}_"
        actions = np.asarray(archive[prefix + "action"], dtype=np.float32)
        states = np.asarray(archive[prefix + "state"], dtype=np.float32)
        next_states = np.asarray(archive[prefix + "next_state"], dtype=np.float32)
        rewards = np.asarray(archive[prefix + "reward"], dtype=np.int16)
        r4_step = int(control["first_r4_step"])
        task.get_observation = original_get_observation
        env.unwrapped._format_raw_obs = original_format
        obs, _ = env.reset(seed=int(episode["environment_seed"]))
        if (_mujoco_state_sha256(physics.data) != episode["initial_state_sha256"]
                or _observation_image_sha256(obs["pixels"]["top"])
                != episode["initial_observation_sha256"]):
            raise ValueError("Known-contact control reset hash mismatch")
        def state_only_observation(self, sim_physics):
            return {"qpos": self.get_qpos(sim_physics)}
        def state_only_format(self, raw):
            return {"agent_pos": raw["qpos"]}
        task.get_observation = state_only_observation.__get__(task)
        env.unwrapped._format_raw_obs = state_only_format.__get__(env.unwrapped)
        for step, action in enumerate(actions[:r4_step], start=1):
            if not np.allclose(obs["agent_pos"], states[step - 1], atol=1e-6, rtol=0):
                raise ValueError("Known-contact control pre-state mismatch")
            obs, reward, _, _, _ = env.step(action)
            if (int(reward) != int(rewards[step - 1])
                    or not np.allclose(obs["agent_pos"], next_states[step - 1], atol=1e-6, rtol=0)):
                raise ValueError("Known-contact control saved-action replay mismatch")
        receiver, table, _ = contacts_for(physics, mujoco)
        if not receiver or table or int(reward) != 4:
            raise ValueError("Saved R4 contact control did not reproduce exact off-table contact")
        control_distance = clearances_cm(mujoco, distance_model, distance_data, physics.data,
                                         cube_geom, receiver_geom)
        distance_samples.append({"training_seed": seed, "initial_state_id": start,
                                 "failed_model": model, "step": r4_step,
                                 "receiver_contact_exact": receiver, "cube_table_contact": table,
                                 "nativeccd_enabled": nativeccd_enabled, **control_distance,
                                 "mujoco_model_disableflags": model_disableflags,
                                 "nativeccd_disable_mask": nativeccd_disable_mask,
                                 "control_type": "saved_R4_contact"})
        for archive in trace_archives.values():
            archive.close()
    finally:
        task.get_observation = original_get_observation
        env.unwrapped._format_raw_obs = original_format
        env.close()
    if len(detail) != 118 or Counter(r["failed_model"] for r in detail) != Counter(EXPECTED_FAILURES):
        raise ValueError("Failure replay coverage does not match expected both-S10 failures")
    return detail, distance_samples


def parse_saved_failures(path: Path, expected: list[dict]) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 118:
        raise ValueError("Saved failure replay detail is incomplete")
    bool_fields = ("discordant_pair", "other_model_R4_success", "reset_state_hash_match",
                   "saved_state_reward_parity", "post_s10_table_recontact",
                   "terminal_cube_table_contact", "receiver_contact_table_supported",
                   "nativeccd_enabled") + tuple(
                       f"off_table_within_{t}cm" for t in THRESHOLDS_CM)
    int_fields = ("training_seed", "random_set", "initial_state_id", "s10_confirmation_step",
                  "steps_replayed", "episode_index", "off_table_observed_steps_after_s10",
                  "step_of_minimum_off_table_clearance", "post_s10_zero_scalar_nonzero_witness_steps_n",
                  "mujoco_model_disableflags", "nativeccd_disable_mask")
    float_fields = ("cube_start_x_cm", "cube_start_y_cm", "terminal_cube_x_cm", "terminal_cube_y_cm",
                    "minimum_off_table_receiver_surface_clearance_cm",
                    "api_scalar_at_minimum_clearance_cm", "witness_segment_at_minimum_clearance_cm")
    for row in rows:
        row.pop("off_table_within_0cm", None)  # earlier draft had an ambiguous zero-gap flag
        for name in bool_fields:
            if row[name] not in ("True", "False"):
                raise ValueError(f"Invalid boolean in saved replay detail: {name}={row[name]}")
            row[name] = row[name] == "True"
        for name in int_fields:
            row[name] = int(row[name])
        for name in float_fields:
            row[name] = float(row[name])
        for name in ("first_post_s10_table_contact_step", "last_post_s10_table_contact_step",
                     "first_receiver_contact_table_supported_step"):
            row[name] = int(row[name]) if row[name] else ""
        row["training_demo_cell_count_3cm"] = (int(row["training_demo_cell_count_3cm"])
                                               if row["training_demo_cell_count_3cm"] else "")
    expected_keys = {(r["training_seed"], r["initial_state_id"], r["failed_model"]) for r in expected}
    actual_keys = {(r["training_seed"], r["initial_state_id"], r["failed_model"]) for r in rows}
    if actual_keys != expected_keys:
        raise ValueError("Saved detailed failures do not match the current verified both-S10 cohort")
    return rows


def summaries(detail: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    by_seed_model, by_coverage, by_pair_type = [], [], []
    coverage_groups = ("0", "1", "2+", "outside_estimated_grid")
    for seed in SEEDS:
        for model, _ in MODELS:
            group = [r for r in detail if r["training_seed"] == seed and r["failed_model"] == model]
            discordant = [r for r in group if r["discordant_pair"]]
            if not group:
                raise ValueError(f"No failure paths for seed/model {seed}/{model}")
            record = {"training_seed": seed, "random_set": seed - 2, "failed_model": model,
                      "both_s10_failure_paths_n": len(group), "discordant_pair_failures_n": len(discordant),
                      "neither_r4_pair_failures_n": len(group) - len(discordant),
                      "post_s10_table_recontact_n": sum(r["post_s10_table_recontact"] for r in group),
                      "terminal_table_contact_n": sum(r["terminal_cube_table_contact"] for r in group),
                      "receiver_contact_while_table_supported_n": sum(
                          r["receiver_contact_table_supported"] for r in group),
                      "no_off_table_approach_within_4cm_n": sum(
                          not r[f"off_table_within_{PRIMARY_THRESHOLD_CM}cm"] for r in group),
                      "median_min_off_table_clearance_cm": round(float(np.median(
                          [r["minimum_off_table_receiver_surface_clearance_cm"] for r in group])), 4)}
            for threshold in THRESHOLDS_CM:
                record[f"off_table_within_{threshold}cm_n"] = sum(
                    r[f"off_table_within_{threshold}cm"] for r in group)
                record[f"discordant_off_table_within_{threshold}cm_n"] = sum(
                    r[f"off_table_within_{threshold}cm"] for r in discordant)
            by_seed_model.append(record)
            for pair_type, subset in (("discordant", discordant),
                                      ("neither_R4", [r for r in group if not r["discordant_pair"]])):
                if not subset:
                    continue
                pair_summary = {
                    "training_seed": seed, "failed_model": model,
                    "pair_type": pair_type, "failure_paths_n": len(subset),
                    "post_s10_table_recontact_n": sum(r["post_s10_table_recontact"] for r in subset),
                    "terminal_table_contact_n": sum(r["terminal_cube_table_contact"] for r in subset),
                    "receiver_contact_while_table_supported_n": sum(
                        r["receiver_contact_table_supported"] for r in subset),
                    "near_receiver_within_4cm_n": sum(r[f"off_table_within_{PRIMARY_THRESHOLD_CM}cm"]
                                                       for r in subset),
                    "no_off_table_approach_within_4cm_n": sum(
                        not r[f"off_table_within_{PRIMARY_THRESHOLD_CM}cm"] for r in subset),
                    "median_min_off_table_clearance_cm": round(float(np.median([
                        r["minimum_off_table_receiver_surface_clearance_cm"] for r in subset])), 4),
                }
                for threshold in THRESHOLDS_CM:
                    pair_summary[f"off_table_within_{threshold}cm_n"] = sum(
                        r[f"off_table_within_{threshold}cm"] for r in subset)
                by_pair_type.append(pair_summary)
            for coverage in coverage_groups:
                subset = [r for r in group if r["training_coverage_group"] == coverage]
                if not subset:
                    continue
                row = {"training_seed": seed, "failed_model": model,
                       "training_demo_cell_count_group": coverage,
                       "failure_paths_n": len(subset),
                       "discordant_pair_failures_n": sum(r["discordant_pair"] for r in subset),
                       "post_s10_table_recontact_n": sum(r["post_s10_table_recontact"] for r in subset),
                       "terminal_table_contact_n": sum(r["terminal_cube_table_contact"] for r in subset),
                       "no_off_table_approach_within_4cm_n": sum(
                           not r[f"off_table_within_{PRIMARY_THRESHOLD_CM}cm"] for r in subset),
                       "median_min_off_table_clearance_cm": round(float(np.median([
                           r["minimum_off_table_receiver_surface_clearance_cm"] for r in subset])), 4)}
                for threshold in THRESHOLDS_CM:
                    row[f"off_table_within_{threshold}cm_n"] = sum(
                        r[f"off_table_within_{threshold}cm"] for r in subset)
                by_coverage.append(row)
    if sum(r["both_s10_failure_paths_n"] for r in by_seed_model) != 118:
        raise ValueError("Per-seed failure denominator does not sum to 118")
    if sum(r["failure_paths_n"] for r in by_pair_type if r["pair_type"] == "discordant") != 66:
        raise ValueError("Discordant failure path summary does not sum to 66")
    if sum(r["failure_paths_n"] for r in by_pair_type if r["pair_type"] == "neither_R4") != 52:
        raise ValueError("Neither-R4 failure path summary does not sum to 52")
    return by_seed_model, by_coverage, by_pair_type


def pair_rows(detail: list[dict]) -> list[dict]:
    rows = []
    for r in detail:
        if r["discordant_pair"]:
            rows.append({"training_seed": r["training_seed"], "random_set": r["random_set"],
                         "initial_state_id": r["initial_state_id"],
                         "R4_winner": r["other_model"], "failed_model": r["failed_model"],
                         "minimum_off_table_receiver_surface_clearance_cm": r[
                             "minimum_off_table_receiver_surface_clearance_cm"],
                         "post_s10_table_recontact": r["post_s10_table_recontact"],
                         "terminal_cube_table_contact": r["terminal_cube_table_contact"],
                         "receiver_contact_table_supported": r["receiver_contact_table_supported"],
                         "primary_failure_pattern_4cm": r["primary_failure_pattern_4cm"],
                         "training_coverage_group": r["training_coverage_group"],
                         "training_demo_cell_count_3cm": r["training_demo_cell_count_3cm"],
                         "cube_start_x_cm": r["cube_start_x_cm"], "cube_start_y_cm": r["cube_start_y_cm"]})
    if len(rows) != 66:
        raise ValueError(f"Expected 66 discordant pairs; got {len(rows)}")
    return rows


def discordant_winner_summary(detail: list[dict]) -> list[dict]:
    summaries = []
    expected = {"GR00T": 52, "Qwen": 14}
    for winner in ("GR00T", "Qwen"):
        group = [r for r in detail if r["discordant_pair"] and r["other_model"] == winner]
        if len(group) != expected[winner]:
            raise ValueError(f"Unexpected discordant winner denominator for {winner}: {len(group)}")
        loser = "Qwen" if winner == "GR00T" else "GR00T"
        row = {"R4_winner": winner, "failed_model": loser, "discordant_pairs_n": len(group),
               "post_s10_table_recontact_n": sum(r["post_s10_table_recontact"] for r in group),
               "terminal_cube_table_contact_n": sum(r["terminal_cube_table_contact"] for r in group),
               "receiver_contact_while_table_supported_n": sum(
                   r["receiver_contact_table_supported"] for r in group),
               "no_off_table_approach_within_4cm_n": sum(
                   not r[f"off_table_within_{PRIMARY_THRESHOLD_CM}cm"] for r in group),
               "median_min_off_table_clearance_cm": round(float(np.median([
                   r["minimum_off_table_receiver_surface_clearance_cm"] for r in group])), 4)}
        for threshold in THRESHOLDS_CM:
            row[f"off_table_within_{threshold}cm_n"] = sum(
                r[f"off_table_within_{threshold}cm"] for r in group)
        summaries.append(row)
    return summaries


def distance_validation_rows(samples: list[dict]) -> list[dict]:
    failed = [r for r in samples if not r.get("receiver_contact_exact")
              and not r.get("cube_table_contact") and "clearance_cm" in r]
    if not failed:
        raise ValueError("No saved noncontact states available for geometry-distance checks")
    rows = []
    for threshold in (1, 2, 4, 8):
        sample = min(failed, key=lambda r: abs(r["clearance_cm"] - threshold))
        rows.append({"control_type": f"saved_failure_state_nearest_{threshold}cm",
                     "training_seed": sample["training_seed"],
                     "initial_state_id": sample["initial_state_id"],
                     "model": sample["failed_model"], "step": sample["step"],
                     "exact_receiver_contact": sample["receiver_contact_exact"],
                     "cube_table_contact": sample["cube_table_contact"],
                     "nativeccd_enabled": sample["nativeccd_enabled"],
                     "api_signed_distance_cm": round(sample["distance_scalar_cm"], 6),
                     "witness_segment_length_cm": round(sample["witness_segment_cm"], 6),
                     "clearance_used_cm": round(sample["clearance_cm"], 6),
                     "abs_scalar_witness_difference_cm": round(abs(
                         sample["distance_scalar_cm"] - sample["witness_segment_cm"]), 6)})
    sample = min((r for r in failed if r["clearance_cm"] > 8),
                 key=lambda r: r["clearance_cm"] - 8, default=None)
    if sample is None:
        raise ValueError("No off-table noncontact state above 8 cm for distance control")
    rows.append({"control_type": "known_off_table_noncontact", "training_seed": sample["training_seed"],
                 "initial_state_id": sample["initial_state_id"], "model": sample["failed_model"],
                 "step": sample["step"], "exact_receiver_contact": False, "cube_table_contact": False,
                 "nativeccd_enabled": sample["nativeccd_enabled"],
                 "api_signed_distance_cm": round(sample["distance_scalar_cm"], 6),
                 "witness_segment_length_cm": round(sample["witness_segment_cm"], 6),
                 "clearance_used_cm": round(sample["clearance_cm"], 6),
                 "abs_scalar_witness_difference_cm": round(abs(
                     sample["distance_scalar_cm"] - sample["witness_segment_cm"]), 6)})
    success = [r for r in samples if r.get("control_type") == "saved_R4_contact"]
    if len(success) != 1 or not success[0]["receiver_contact_exact"] or success[0]["cube_table_contact"]:
        raise ValueError("Saved R4 contact control is missing or invalid")
    sample = success[0]
    rows.append({"control_type": "known_R4_off_table_contact", "training_seed": sample["training_seed"],
                 "initial_state_id": sample["initial_state_id"], "model": sample["failed_model"],
                 "step": sample["step"], "exact_receiver_contact": True, "cube_table_contact": False,
                 "nativeccd_enabled": sample["nativeccd_enabled"],
                 "api_signed_distance_cm": round(sample["distance_scalar_cm"], 6),
                 "witness_segment_length_cm": round(sample["witness_segment_cm"], 6),
                 "clearance_used_cm": round(sample["clearance_cm"], 6),
                 "abs_scalar_witness_difference_cm": round(abs(
                     sample["distance_scalar_cm"] - sample["witness_segment_cm"]), 6)})
    return rows


def make_figure(summary_rows: list[dict], out_path: Path) -> None:
    colors = {"GR00T": "#2878a8", "Qwen": "#d17b2e"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.8), gridspec_kw={"width_ratios": [1.0, 1.25]})
    labels = ["Table recontact after S10", "Cube ends touching table", "Receiver touches cube while table-supported"]
    fields = ["post_s10_table_recontact_n", "terminal_table_contact_n", "receiver_contact_while_table_supported_n"]
    y = np.arange(3)
    for model in ("GR00T", "Qwen"):
        rows = [r for r in summary_rows if r["failed_model"] == model]
        n = sum(r["both_s10_failure_paths_n"] for r in rows)
        counts = [sum(r[field] for r in rows) for field in fields]
        shares = np.asarray(counts, dtype=float) / n
        offset = -0.14 if model == "GR00T" else 0.14
        left.barh(y + offset, shares, height=0.25, color=colors[model], label=f"{model} failures (n={n})")
        for i, count in enumerate(counts):
            left.text(shares[i] + 0.012, y[i] + offset, f"{count}/{n}", va="center", fontsize=8)
    left.set_yticks(y, labels)
    left.invert_yaxis()
    left.set_xlim(0, 1.14)
    left.set_xlabel("Share of failed paths")
    left.set_title("Cube/contact events can overlap", fontsize=10)
    left.grid(axis="x", alpha=0.2)
    left.legend(loc="lower right", frameon=False, fontsize=7)

    thresholds = list(THRESHOLDS_CM)
    for model in ("GR00T", "Qwen"):
        rows = [r for r in summary_rows if r["failed_model"] == model]
        n = sum(r["both_s10_failure_paths_n"] for r in rows)
        counts = [sum(r[f"off_table_within_{t}cm_n"] for r in rows) for t in thresholds]
        right.plot(thresholds, np.asarray(counts) / n, marker="o", lw=2,
                   color=colors[model], label=f"{model} all failures (n={n})")
        dn = sum(r["discordant_pair_failures_n"] for r in rows)
        dcounts = [sum(r[f"discordant_off_table_within_{t}cm_n"] for r in rows) for t in thresholds]
        right.plot(thresholds, np.asarray(dcounts) / dn, marker="s", lw=1.6, ls="--",
                   color=colors[model], label=f"{model} discordant failures (n={dn})")
        primary_index = thresholds.index(PRIMARY_THRESHOLD_CM)
        right.annotate(f"{dcounts[primary_index]}/{dn}",
                       (PRIMARY_THRESHOLD_CM, dcounts[primary_index] / dn),
                       xytext=(0, -14 if model == "GR00T" else 10), textcoords="offset points", ha="center",
                       fontsize=7, color=colors[model])
    right.axvline(PRIMARY_THRESHOLD_CM, color="#555555", ls="--", lw=1)
    right.set_xticks(thresholds, [f"≤{t} cm" for t in thresholds])
    right.set_ylim(-0.04, 1.05)
    right.set_ylabel("Share approaching receiver while off table")
    right.set_title("Near-approach result depends on clearance threshold", fontsize=10)
    right.grid(alpha=0.2)
    right.legend(loc="lower right", frameon=False, fontsize=7)
    fig.suptitle("ALOHA R4 failures after both heads sustained pickup", fontsize=12, y=1.02)
    fig.text(0.5, -0.02,
             "Exact MuJoCo contacts; near-approach uses cube–receiver-geom witness-point clearance. "
             "Table recontact and receiver approach are separate, overlapping observations.",
             ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def input_records(training_path: Path) -> list[dict]:
    records = []
    paths = [HANDOVER_DIR / "manifest.json", HANDOVER_DIR / "episode_handover_events.csv",
             HANDOVER_DIR / "paired_both_sustained_pickup_events.csv",
             HANDOVER_DIR / "replay_validation.csv", training_path,
             ROOT / "scripts" / "analysis" / "analyze_aloha_handover.py",
             ROOT / "scripts" / "analysis" / "analyze_aloha_r4_failures.py",
             ROOT / "envs" / "aloha_env.py"]
    for seed in SEEDS:
        for model, _ in MODELS:
            result_path, trace_path = source_paths(seed, model)
            paths.extend((result_path, trace_path))
    try:
        import gym_aloha
        import gym_aloha.tasks.sim as sim
        paths.append(Path(sim.__file__))
        import gym_aloha.constants as constants
        paths.append(Path(constants.__file__))
        assets = Path(gym_aloha.__file__).parent / "assets"
        paths.extend(sorted(path for path in assets.rglob("*") if path.is_file() and path.suffix.lower() in
                            (".xml", ".stl", ".obj", ".msh", ".dae", ".ply")))
    except ImportError:
        pass
    for path in paths:
        if path.is_file():
            records.append({"path": path.relative_to(ROOT).as_posix() if ROOT in path.parents else str(path),
                            "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    return records


def report(detail: list[dict], by_seed_model: list[dict], by_coverage: list[dict],
           by_pair_type: list[dict], pair: list[dict], winner_summary: list[dict],
           geometry_checks: list[dict]) -> str:
    summary_lines = ["| Seed | Failed model | Both-S10 failures | Discordant failures | Neither-R4 failures | "
                     "Post-S10 table recontact | Ends table-supported | Receiver contact while table-supported | "
                     "Near ≤4 cm | No approach within 4 cm | Median minimum clearance |",
                     "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in by_seed_model:
        summary_lines.append(
            f"| {row['training_seed']} | {row['failed_model']} | {row['both_s10_failure_paths_n']} | "
            f"{row['discordant_pair_failures_n']} | {row['neither_r4_pair_failures_n']} | "
            f"{row['post_s10_table_recontact_n']} | {row['terminal_table_contact_n']} | "
            f"{row['receiver_contact_while_table_supported_n']} | "
            f"{row[f'off_table_within_{PRIMARY_THRESHOLD_CM}cm_n']} | "
            f"{row['no_off_table_approach_within_4cm_n']} | "
            f"{row['median_min_off_table_clearance_cm']:.2f} cm |")
    all_counts = {}
    for model, _ in MODELS:
        group = [r for r in detail if r["failed_model"] == model]
        all_counts[model] = {"n": len(group), "discordant": sum(r["discordant_pair"] for r in group),
                             "table": sum(r["post_s10_table_recontact"] for r in group),
                             "terminal": sum(r["terminal_cube_table_contact"] for r in group),
                             "receiver_table": sum(r["receiver_contact_table_supported"] for r in group),
                             "min_cm": np.median([r["minimum_off_table_receiver_surface_clearance_cm"]
                                                  for r in group]),
                             "thresholds": {t: sum(r[f"off_table_within_{t}cm"] for r in group)
                                            for t in THRESHOLDS_CM}}
    threshold_lines = ["| Failure model | Failed paths | ≤1 cm | ≤2 cm | ≤4 cm (one cube width) | ≤8 cm |",
                       "|---|---:|---:|---:|---:|---:|"]
    for model in ("GR00T", "Qwen"):
        x = all_counts[model]
        threshold_lines.append(f"| {model} | {x['n']} | {x['thresholds'][1]} | {x['thresholds'][2]} | "
                               f"{x['thresholds'][4]} | {x['thresholds'][8]} |")
    coverage_lines = ["| Seed | Failed model | Training-demo estimates in matched 3×3 cm cell | Failures | "
                      "Discordant | Table recontact | ≤4 cm off-table | >4 cm off-table |",
                      "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in by_coverage:
        coverage_lines.append(f"| {row['training_seed']} | {row['failed_model']} | "
                              f"{row['training_demo_cell_count_group']} | {row['failure_paths_n']} | "
                              f"{row['discordant_pair_failures_n']} | {row['post_s10_table_recontact_n']} | "
                              f"{row[f'off_table_within_{PRIMARY_THRESHOLD_CM}cm_n']} | "
                              f"{row['no_off_table_approach_within_4cm_n']} |")
    pairtype_lines = ["| Pair subset | Seed | Failed model | Failed paths | Table recontact | Ends table-supported | "
                      "Receiver contact while table-supported | ≤4 cm near | >4 cm no approach | Median minimum gap |",
                      "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in by_pair_type:
        pairtype_lines.append(
            f"| {row['pair_type']} | {row['training_seed']} | {row['failed_model']} | "
            f"{row['failure_paths_n']} | {row['post_s10_table_recontact_n']} | "
            f"{row['terminal_table_contact_n']} | {row['receiver_contact_while_table_supported_n']} | "
            f"{row['near_receiver_within_4cm_n']} | {row['no_off_table_approach_within_4cm_n']} | "
            f"{row['median_min_off_table_clearance_cm']:.2f} cm |")
    winner_lines = ["| R4 winner | Failed model | Discordant pairs | Table recontact | Ends table-supported | "
                    "Receiver contact while table-supported | ≤4 cm near | >4 cm no approach | Median min gap |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in winner_summary:
        winner_lines.append(
            f"| {row['R4_winner']} | {row['failed_model']} | {row['discordant_pairs_n']} | "
            f"{row['post_s10_table_recontact_n']} | {row['terminal_cube_table_contact_n']} | "
            f"{row['receiver_contact_while_table_supported_n']} | "
            f"{row[f'off_table_within_{PRIMARY_THRESHOLD_CM}cm_n']} | "
            f"{row['no_off_table_approach_within_4cm_n']} | "
            f"{row['median_min_off_table_clearance_cm']:.2f} cm |")
    distance_lines = ["| Check state | Seed/start/model/step | Exact receiver contact | Cube/table contact | "
                      "API signed scalar | Witness segment | Gap used | Scalar–segment difference |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in geometry_checks:
        distance_lines.append(
            f"| {row['control_type']} | {row['training_seed']}/{row['initial_state_id']}/"
            f"{row['model']}/{row['step']} | {row['exact_receiver_contact']} | {row['cube_table_contact']} | "
            f"{float(row['api_signed_distance_cm']):.3f} cm | "
            f"{float(row['witness_segment_length_cm']):.3f} cm | "
            f"{float(row['clearance_used_cm']):.3f} cm | "
            f"{float(row['abs_scalar_witness_difference_cm']):.3f} cm |")
    zero_witness_mismatch = sum(r["post_s10_zero_scalar_nonzero_witness_steps_n"] for r in detail)
    gr_winner = next(r for r in winner_summary if r["R4_winner"] == "GR00T")
    q_winner = next(r for r in winner_summary if r["R4_winner"] == "Qwen")
    discordant_seed_lines = []
    for seed in SEEDS:
        seed_pairs = [r for r in pair if r["training_seed"] == seed]
        discordant_seed_lines.append(
            f"| {seed} | {len(seed_pairs)} | "
            f"{sum(r['failed_model'] == 'GR00T' for r in seed_pairs)} | "
            f"{sum(r['failed_model'] == 'Qwen' for r in seed_pairs)} |")
    return fr"""# ALOHA R4 failure paths

This analysis replays saved policy actions only. It performs no policy inference, training, or new rollout. It starts from the 220 matched reset pairs where both policies met the 10-step sustained-pickup criterion and analyzes each failed model path: **118 failed paths total (40 GR00T, 78 Qwen)**. The primary paired comparison is the **66 discordant reset pairs**; 52 were GR00T-only R4 successes and 14 Qwen-only R4 successes. The other 52 failed paths come from 26 neither-R4 pairs.

## What each failure trace shows

R4 is exact receiver-finger/cube collision while the cube is not touching the table. The archived Gym-Aloha reward predicate therefore makes receiver contact while table-supported an R3 event, not R4. Failure indicators below are independent: a path can return to the table and also later approach the receiver while off table. The main label prioritizes table recontact; the detailed CSV keeps all overlapping indicators.

- **Post-S10 table recontact:** exact cube/table contact after the 10-step pickup confirmation; an objective return-to-table/drop proxy, not a force or intent measurement.
- **Terminal table contact:** exact cube/table contact at the last recorded action step.
- **Receiver contact while table-supported:** exact receiver-finger/cube and cube/table contacts at the same step; this is not a transfer under R4.
- **Off-table near approach:** minimum cube-to-receiver-finger surface gap, measured only after S10 while the cube is not contacting the table. A 4 cm gap equals one cube width; the table also reports 1, 2, and 8 cm thresholds. None has an exact reward-scoring off-table receiver-finger collision. Geometric distance and reward contact are kept as separate indicators.
- **No approach within one cube width:** minimum off-table clearance remains greater than 4 cm. This is a threshold-defined observation, not proof that the receiver was never approached at every finer distance.

## Per-seed outcomes

{chr(10).join(summary_lines)}

The table's columns are deliberately not a funnel. Table recontact, receiver contact while table-supported, and near receiver approach can overlap. Use the episode CSV to inspect the path-level overlap.

## Near-approach threshold sensitivity

{chr(10).join(threshold_lines)}

The 4 cm threshold is the primary descriptive cut because the cube geom is 4 cm wide. Thresholds from 1 to 8 cm show whether the classification is sensitive to how close counts as an approach. They do not convert geometric proximity into a grasp attempt or causal explanation.

At the 4 cm cut, the table directly separates near misses (`≤4 cm`) from paths with no off-table approach within one cube width (`>4 cm`). These categories can overlap with post-S10 table recontact.

## Geometry-distance check

Distances were computed with `mj_geomDistance` on a copied model/data state with native CCD enabled (model `disableflags`={detail[0]['mujoco_model_disableflags']}; native-CCD disable bit {detail[0]['nativeccd_disable_mask']}); the action-replay model and data were not changed for measurement. The returned `fromto` points represent closest points on the two geoms. In this MuJoCo build, some convex pairs returned a zero scalar while those points were separated. For positive clearances, the reported gap therefore uses the Euclidean length between the witness points when nonzero; the signed scalar is retained for penetration and zero-length contact. The maximum query distance was 2 m, larger than the workspace. The table below compares both values near each threshold and includes saved noncontact/contact controls.

{chr(10).join(distance_lines)}

Across failed-path steps, the MuJoCo scalar returned zero with a nonzero witness segment in {zero_witness_mismatch} observations. These were corrected from the segment length and not counted as zero-clearance contact. This remains a geometry-based proximity measure, not a force or grasp measurement. See the [MuJoCo 3.8.0 API reference](https://mujoco.readthedocs.io/en/3.8.0/APIreference/APIfunctions.html#mj_geomDistance) for the distance call and witness segment.

## Matched discordant failures

There are {sum(r['discordant_pair'] for r in detail)} failure paths from the 66 discordant reset pairs. See `r4_discordant_pair_failures.csv` for one row per pair, the successful model, failed model, start position, table-contact indicators, clearance, and training-cell coverage.

| Seed | Discordant reset pairs | GR00T failure paths | Qwen failure paths |
|---:|---:|---:|---:|
{chr(10).join(discordant_seed_lines)}

The following table separates those 66 paired discordant failures from the 52 failure paths in neither-R4 pairs. These are counts among failed paths, not success-rate denominators.

{chr(10).join(pairtype_lines)}

Pooled by which model won the paired start, the losing policy’s failure-path markers are:

{chr(10).join(winner_lines)}

The 4 cm near-approach share is {gr_winner['off_table_within_4cm_n']}/{gr_winner['discordant_pairs_n']} for Qwen failures on GR00T-winning starts and {q_winner['off_table_within_4cm_n']}/{q_winner['discordant_pairs_n']} for GR00T failures on Qwen-winning starts. Table recontact occurs in {gr_winner['post_s10_table_recontact_n']} and {q_winner['post_s10_table_recontact_n']} paths, respectively. These markers appear in both directions and do not by themselves isolate the action-level cause; the Qwen-winning subset has only 14 pairs.

## Training-position coverage

Initial cube positions are taken from the verified MuJoCo reset state and assigned to the existing 3×3 cm grid used by the ALOHA training-position analysis. The cell count is based on 45 **estimated training-demo positions**, not every original frame or a complete occupancy map. Thus this is a coarse contextual grouping, not a precise measure of training density. `outside_estimated_grid` means the reset falls outside the mapped 0–21 cm × 39–60 cm area.

{chr(10).join(coverage_lines)}

## Figure

![ALOHA R4 failure contact and approach analysis](aloha_r4_failure_classification.png)

Left: exact table and receiver-contact markers among all both-S10 failed paths; these categories overlap. Right: share of failed paths that came within the selected surface-clearance thresholds while off table. Values are counts over each model's failure denominator.

## Limits

These are path descriptions conditioned on both policies having sustained pickup, a post-policy subset. The 66 discordant resets are paired by seed and start; episodes are not independent training replicates. Surface distance describes geometry, not vision, intent, force, or successful grasp. Table recontact is a simulator contact signal and may include a transient touch; final table contact is reported separately. A path can both contact the table and later approach the receiver, so the summary does not force an exclusive single-cause explanation.

## Reproduction

Run from the repository root in the existing `vla` environment:

```powershell
C:\Users\SK\miniconda3\envs\vla\python.exe scripts/analysis/analyze_aloha_r4_failures.py
```

This replays only the 118 saved failed paths from the both-S10 subset. The source final-test JSON and saved action traces are local durable data under `asset/durable/aloha` and may be ignored by Git. Script, environment source, selected inputs, and generated artifacts are hashed in `manifest.json`.
"""


def build(detail: list[dict], selected_pairs: list[dict], training_path: Path,
          geometry_checks: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by_seed_model, by_coverage, by_pair_type = summaries(detail)
    discordant = pair_rows(detail)
    winner_summary = discordant_winner_summary(detail)
    all_rows = [r for r in detail if not r["discordant_pair"]]
    write_csv(OUT / "r4_failure_episodes.csv", detail)
    write_csv(OUT / "r4_discordant_pair_failures.csv", discordant)
    write_csv(OUT / "r4_failure_summary_by_seed.csv", by_seed_model)
    write_csv(OUT / "r4_failure_summary_by_coverage.csv", by_coverage)
    write_csv(OUT / "r4_failure_summary_by_pair_type.csv", by_pair_type)
    write_csv(OUT / "r4_discordant_summary_by_winner.csv", winner_summary)
    write_csv(OUT / "r4_distance_method_validation.csv", geometry_checks)
    make_figure(by_seed_model, OUT / "aloha_r4_failure_classification.png")
    report_text = report(detail, by_seed_model, by_coverage, by_pair_type, discordant,
                         winner_summary, geometry_checks)
    (OUT / "report.md").write_text(report_text, encoding="utf-8")
    inputs = input_records(training_path)
    output_names = ("aloha_r4_failure_classification.png", "r4_failure_episodes.csv",
                    "r4_discordant_pair_failures.csv", "r4_failure_summary_by_seed.csv",
                    "r4_failure_summary_by_coverage.csv", "r4_failure_summary_by_pair_type.csv",
                    "r4_discordant_summary_by_winner.csv", "r4_distance_method_validation.csv", "report.md")
    outputs = [{"path": name, "size_bytes": (OUT / name).stat().st_size,
                "sha256": sha256(OUT / name)} for name in output_names]
    manifest = {
        "scope": "Saved-action replay of failed paths among matched ALOHA both-S10 reset pairs; no training or policy inference.",
        "both_s10_pairs": len(selected_pairs), "discordant_pairs": len(discordant),
        "discordant_pair_counts_by_seed": dict(Counter(r["training_seed"] for r in discordant)),
        "failed_paths_total": len(detail),
        "failed_paths_by_model": dict(Counter(r["failed_model"] for r in detail)),
        "neither_r4_pair_failure_paths": len(all_rows),
        "sustained_pickup_definition": "10 consecutive exact donor/right-finger-cube contact steps without cube/table contact; analysis starts at the saved confirmation step.",
        "official_r4_definition": "Exact receiver/left-finger-cube contact while the cube is not contacting the table.",
        "table_recontact_definition": "Any exact cube/table geometry contact after sustained-pickup confirmation.",
        "receiver_approach_distance": "Signed MuJoCo surface clearance between red_box and vx300s_left/10_left_gripper_finger; evaluated only on post-S10 steps without cube/table contact.",
        "distance_method": "On a separate copied MuJoCo model/data state, use nonzero witness segment length for nonpenetrating clearance; retain the scalar for signed penetration/zero-length contacts. Native CCD remains enabled.",
        "nativeccd_enabled": bool(all(r["nativeccd_enabled"] for r in detail)),
        "mujoco_model_disableflags": detail[0]["mujoco_model_disableflags"],
        "nativeccd_disable_mask": detail[0]["nativeccd_disable_mask"],
        "witness_scalar_zero_nonzero_segment_steps": sum(
            r["post_s10_zero_scalar_nonzero_witness_steps_n"] for r in detail),
        "thresholds_cm": list(THRESHOLDS_CM),
        "primary_near_threshold_cm": PRIMARY_THRESHOLD_CM,
        "cube_width_cm": 4.0,
        "training_coverage": "Approximate 3x3 cm cells from 45 estimated training-demo positions in docs/analysis/aloha_position/training_estimates.csv.",
        "inputs": inputs,
        "outputs": outputs,
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "gymnasium": importlib.metadata.version("gymnasium"),
                    "gym-aloha": importlib.metadata.version("gym-aloha"),
                    "mujoco": importlib.metadata.version("mujoco"),
                    "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    self_check()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-verified-replay", action="store_true",
                        help="rebuild summaries from this script's previously parity-checked episode CSV")
    args = parser.parse_args()
    handover, events, validations, selected_pairs, failures, all_pair_keys = load_inputs()
    del handover, all_pair_keys
    coverage_counts, training_path = training_cells()
    csv_path = OUT / "r4_failure_episodes.csv"
    if args.reuse_verified_replay:
        detail = parse_saved_failures(csv_path, failures)
        validation_path = OUT / "r4_distance_method_validation.csv"
        if not validation_path.is_file():
            raise FileNotFoundError("No saved geometry-distance validation table to reuse")
        with validation_path.open(newline="", encoding="utf-8") as stream:
            geometry_checks = list(csv.DictReader(stream))
    else:
        detail, distance_samples = replay_failures(failures, validations, coverage_counts, events)
        geometry_checks = distance_validation_rows(distance_samples)
        OUT.mkdir(parents=True, exist_ok=True)
        write_csv(csv_path, detail)
    build(detail, selected_pairs, training_path, geometry_checks)
    print(f"classified {len(detail)} failed paths; {sum(r['discordant_pair'] for r in detail)} are from discordant pairs")
    print(f"artifacts: {OUT}")


if __name__ == "__main__":
    main()
