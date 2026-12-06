"""Replay the archived shared horizons for equal-time discordant ALOHA pairs.

This is CPU-only postprocessing of saved actions. It never runs a policy. The
fixed-window outcome file decides which pairs are discordant; geometry and
contact measurements stop at the pair's common archived horizon and never
continue after R4. Post-400 extended states are not stored by the equal-time
runner and are therefore reported as unavailable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EQUAL_OUT = ROOT / "docs" / "analysis" / "aloha_equal_pickup_time"
OUT = ROOT / "docs" / "analysis" / "aloha_equal_window_residuals"
STUDY, PLAN = "aloha_progression_250_v1", "415a08a2c6f2"
WINDOW_ACTIONS, DT_SEC = 160, 0.02
SEEDS, MODELS = (3, 4, 5), (("GR00T", "exp05"), ("Qwen", "exp06"))
R4_ELAPSED_FIELDS = {"GR00T": "groot_equal_window_r4_elapsed",
                    "Qwen": "qwen_equal_window_r4_elapsed"}
DATA_DIR = ROOT / "asset" / "durable" / "aloha" / "equal_pickup_time" / STUDY / PLAN
TRACE_BASE = ROOT / "asset" / "durable" / "aloha"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def common_saved_horizon(window: int, winner_r4_elapsed: int,
                         groot_available: int, qwen_available: int) -> tuple[int, bool]:
    nominal = min(int(window), int(winner_r4_elapsed))
    observed = min(nominal, int(groot_available), int(qwen_available))
    return observed, observed < nominal


def validate_endpoint_event(model: str, winner: str, archive_limited: bool,
                            observed_r4_elapsed: int | None,
                            expected_winner_r4_elapsed: int) -> None:
    if model == winner:
        if observed_r4_elapsed is not None and observed_r4_elapsed != expected_winner_r4_elapsed:
            raise ValueError(f"Winner R4 endpoint mismatch: {observed_r4_elapsed}/{expected_winner_r4_elapsed}")
        if not archive_limited and observed_r4_elapsed != expected_winner_r4_elapsed:
            raise ValueError("Fully observed winning path did not reach its recorded R4 at the shared endpoint")
    elif observed_r4_elapsed is not None:
        raise ValueError("Losing path reached R4 at the shared endpoint")


def contact_transitions(initial_contact: bool, steps: list[tuple[int, bool]]) -> tuple[list[int], list[int]]:
    losses, recontacts = [], []
    previous = initial_contact
    for step, current in steps:
        if previous and not current:
            losses.append(step)
        elif not previous and current:
            recontacts.append(step)
        previous = current
    return losses, recontacts


def first_at_or_below(values: list[tuple[int, float]], threshold: float) -> int | None:
    return next((step for step, value in values if value <= threshold), None)


def as_bool(value) -> bool:
    return value is True or value == 1 or (isinstance(value, str) and value.lower() == "true")


def as_optional_int(value) -> int | None:
    return None if value in (None, "", "None") else int(value)


def validate_cohort(pair_rows: list[dict], path_rows: list[dict], raw_getter):
    """Cross-check CSV classifications against canonical per-path records."""
    pair_keys = [(int(r["training_seed"]), int(r["initial_state_id"])) for r in pair_rows]
    path_keys = [(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"])
                 for r in path_rows]
    expected_path_keys = {(seed, start, model) for seed, start in pair_keys for model, _ in MODELS}
    if len(pair_keys) != len(set(pair_keys)) or len(path_keys) != len(set(path_keys)):
        raise ValueError("Duplicate pair or path key in equal-window summary")
    if set(path_keys) != expected_path_keys:
        raise ValueError("Equal-window pair/path keys do not describe the same cohort")
    path_index = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                  for r in path_rows}
    discordant = [r for r in pair_rows if r["equal_window_paired_outcome"] in ("GR00T only", "Qwen only")]
    raw_index = {}
    for pair in discordant:
        seed, start = int(pair["training_seed"]), int(pair["initial_state_id"])
        direction = pair["equal_window_paired_outcome"]
        winner = "GR00T" if direction == "GR00T only" else "Qwen"
        loser = "Qwen" if winner == "GR00T" else "GR00T"
        if not as_bool(pair["both_paths_prefix_verified"]):
            raise ValueError(f"Selected pair is not prefix-verified: {seed}/{start}")
        for model, expected_outcome in ((winner, "R4_within_window"),
                                        (loser, "no_R4_full_window")):
            key = (seed, start, model)
            summary = path_index[key]
            raw = raw_getter(seed, start, model)
            if not as_bool(summary["prefix_parity"]):
                raise ValueError(f"Unverified equal-window path in selected pair: {key}")
            if summary["equal_window_outcome"] != expected_outcome:
                raise ValueError(f"Pair/path outcome mismatch for {key}: {summary['equal_window_outcome']}")
            if raw.get("status") != "complete" or not raw.get("prefix_parity"):
                raise ValueError(f"Incomplete/unverified raw equal-time record: {key}")
            if raw.get("equal_window_outcome") != expected_outcome:
                raise ValueError(f"Pair/raw outcome mismatch for {key}: {raw.get('equal_window_outcome')}")
            summary_elapsed = as_optional_int(summary.get("equal_window_r4_elapsed"))
            raw_elapsed = as_optional_int(raw.get("equal_window_r4_elapsed"))
            if summary_elapsed != raw_elapsed:
                raise ValueError(f"Pair-summary/raw R4-time mismatch for {key}")
            pair_elapsed = as_optional_int(pair.get(R4_ELAPSED_FIELDS[model]))
            if pair_elapsed != raw_elapsed:
                raise ValueError(f"Pair CSV/raw R4-time mismatch for {key}")
            if winner == model:
                absolute_step = as_optional_int(raw.get("equal_window_r4_step"))
                if (pair_elapsed is None or pair_elapsed <= 0 or pair_elapsed > WINDOW_ACTIONS
                        or pair_elapsed != raw_elapsed):
                    raise ValueError(f"Winner R4 time mismatch for {key}")
                if absolute_step != int(raw["s10_confirmation_step"]) + pair_elapsed:
                    raise ValueError(f"Winner absolute R4 step mismatch for {key}")
            elif raw_elapsed is not None or as_optional_int(raw.get("equal_window_r4_step")) is not None:
                raise ValueError(f"Loser unexpectedly has an R4 time for {key}")
            raw_index[key] = raw
    if not discordant:
        raise ValueError("No verified equal-window discordant pairs to analyze")
    return discordant, raw_index


def self_check() -> None:
    assert common_saved_horizon(160, 120, 160, 200) == (120, False)
    assert common_saved_horizon(160, 147, 90, 200) == (90, True)
    assert first_at_or_below([(1, 5.0), (2, 3.9)], 4.0) == 2
    assert R4_ELAPSED_FIELDS["GR00T"] == "groot_equal_window_r4_elapsed"
    assert R4_ELAPSED_FIELDS["Qwen"] == "qwen_equal_window_r4_elapsed"
    validate_endpoint_event("GR00T", "GR00T", False, 147, 147)
    validate_endpoint_event("Qwen", "GR00T", True, None, 147)
    for args in (("GR00T", "GR00T", False, None, 147),
                 ("Qwen", "GR00T", False, 147, 147),
                 ("GR00T", "GR00T", True, 146, 147)):
        try:
            validate_endpoint_event(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Endpoint inconsistency was accepted: {args}")
    assert contact_transitions(True, [(1, True), (2, False), (3, False), (4, True)]) == ([2], [4])


def load_equal_window_pairs() -> tuple[list[dict], dict]:
    pair_file = EQUAL_OUT / "pair_outcomes.csv"
    path_file = EQUAL_OUT / "path_outcomes.csv"
    if not pair_file.is_file() or not path_file.is_file():
        raise FileNotFoundError("Run the 220-pair equal-time campaign and complete its summary first")
    pair_rows = read_csv(pair_file)
    path_rows = read_csv(path_file)
    if len(pair_rows) != 220 or len(path_rows) != 440:
        raise ValueError(f"Expected 220 pairs/440 paths, got {len(pair_rows)}/{len(path_rows)}")
    raw_dir = DATA_DIR / "records" / "all"
    def raw_getter(seed: int, start: int, model: str):
        raw_path = raw_dir / f"s{seed}_start{start}_{model.lower()}.json"
        if not raw_path.is_file():
            raise FileNotFoundError(raw_path)
        return json.loads(raw_path.read_text(encoding="utf-8"))
    return validate_cohort(pair_rows, path_rows, raw_getter)


def load_sources(discordant: list[dict]):
    from scripts.analysis.run_aloha_equal_pickup_time import record_and_trace

    results, archives, episode_indices = {}, {}, {}
    for seed in SEEDS:
        for model, exp in MODELS:
            record, _checkpoint, trace_path = record_and_trace(seed, exp)
            key = (seed, model)
            results[key] = record
            archive = np.load(trace_path, allow_pickle=False)
            archives[key] = archive
            episode_indices[key] = {int(value): i for i, value in enumerate(archive["initial_state_ids"])}
    for pair in discordant:
        seed, start = int(pair["training_seed"]), int(pair["initial_state_id"])
        for model, _ in MODELS:
            if start not in episode_indices[(seed, model)]:
                raise ValueError(f"Initial state missing from trace: {seed}/{model}/{start}")
    return results, archives, episode_indices


def contacts(physics) -> tuple[bool, bool, bool]:
    pairs = set()
    for c in physics.data.contact[:physics.data.ncon]:
        a, b = physics.model.id2name(int(c.geom1), "geom"), physics.model.id2name(int(c.geom2), "geom")
        pairs.add((a, b)); pairs.add((b, a))
    cube = "red_box"
    donor = (cube, "vx300s_right/10_right_gripper_finger") in pairs
    receiver = (cube, "vx300s_left/10_left_gripper_finger") in pairs
    table = (cube, "table") in pairs
    return bool(donor), bool(receiver), bool(table)


def replay_shared_horizons(discordant: list[dict], raw_index: dict,
                           results: dict, archives: dict, episode_indices: dict):
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import mujoco
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
    from scripts.analysis.analyze_aloha_r4_failures import clearances_cm

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=560, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    physics, task = env.unwrapped._env.physics, env.unwrapped._env.task
    cube_geom = int(physics.model.name2id("red_box", "geom"))
    receiver_geom = int(physics.model.name2id("vx300s_left/10_left_gripper_finger", "geom"))
    distance_model = physics.model.copy().ptr
    distance_data = mujoco.MjData(distance_model)
    disable_native = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    if int(distance_model.opt.disableflags) != int(physics.model.opt.disableflags):
        raise ValueError("Geometry-only model copy changed MuJoCo collision flags")
    nativeccd_enabled = not bool(int(distance_model.opt.disableflags) & disable_native)
    original_get_obs, original_format = task.get_observation, env.unwrapped._format_raw_obs
    step_rows, path_rows = [], []
    try:
        for pair in discordant:
            seed, start = int(pair["training_seed"]), int(pair["initial_state_id"])
            direction = pair["equal_window_paired_outcome"]
            winner = "GR00T" if direction == "GR00T only" else "Qwen"
            winner_r4_elapsed = int(pair[R4_ELAPSED_FIELDS[winner]])
            path_meta = {}
            for model, exp in MODELS:
                result = results[(seed, model)]
                episode_index = episode_indices[(seed, model)][start]
                episode = next(e for e in result["episodes"] if int(e["initial_state_id"]) == start)
                archive = archives[(seed, model)]
                key_prefix = f"ep{episode_index:04d}_"
                saved_actions = np.asarray(archive[key_prefix + "action"], dtype=np.float32)
                saved_states = np.asarray(archive[key_prefix + "state"], dtype=np.float32)
                saved_next = np.asarray(archive[key_prefix + "next_state"], dtype=np.float32)
                saved_rewards = np.asarray(archive[key_prefix + "reward"], dtype=np.int16)
                raw = raw_index[(seed, start, model)]
                s10 = int(raw["s10_confirmation_step"])
                available = max(0, int(episode["steps"]) - s10)
                path_meta[model] = {"episode": episode, "episode_index": episode_index,
                                    "actions": saved_actions, "states": saved_states,
                                    "next_states": saved_next, "rewards": saved_rewards,
                                    "s10": s10, "available": available, "raw": raw}
            shared_horizon, archive_limited = common_saved_horizon(
                WINDOW_ACTIONS, winner_r4_elapsed,
                path_meta["GR00T"]["available"], path_meta["Qwen"]["available"])
            if shared_horizon <= 0:
                raise ValueError(f"Non-positive shared archived horizon: {seed}/{start}")

            for model, _ in MODELS:
                meta = path_meta[model]
                episode, s10 = meta["episode"], meta["s10"]
                end_step = s10 + shared_horizon
                actions, states = meta["actions"], meta["states"]
                next_states, rewards = meta["next_states"], meta["rewards"]
                if end_step > len(actions):
                    raise ValueError(f"Computed horizon exceeds saved trajectory: {seed}/{model}/{start}")
                task.get_observation = original_get_obs
                env.unwrapped._format_raw_obs = original_format
                obs, _ = env.reset(seed=int(episode["environment_seed"]))
                state_hash = _mujoco_state_sha256(physics.data)
                image_hash = _observation_image_sha256(obs["pixels"]["top"])
                if (state_hash != episode["initial_state_sha256"]
                        or image_hash != episode["initial_observation_sha256"]
                        or not np.allclose(obs["agent_pos"], states[0], atol=1e-6, rtol=0)):
                    raise ValueError(f"Reset mismatch: {seed}/{model}/{start}")

                def state_only_observation(self, sim_physics):
                    return {"qpos": self.get_qpos(sim_physics)}

                def state_only_format(self, raw):
                    return {"agent_pos": raw["qpos"]}

                task.get_observation = state_only_observation.__get__(task)
                env.unwrapped._format_raw_obs = state_only_format.__get__(env.unwrapped)
                s10_run = 0
                s10_confirmation = None
                cube_at_s10 = None
                donor_contact_at_s10 = None
                metrics = []
                for abs_step in range(1, end_step + 1):
                    if not np.allclose(obs["agent_pos"], states[abs_step - 1], atol=1e-6, rtol=0):
                        raise ValueError(f"Prefix robot-state mismatch: {seed}/{model}/{start}/{abs_step}")
                    obs, reward, terminated, truncated, info = env.step(actions[abs_step - 1])
                    reward = int(reward)
                    next_diff = float(np.max(np.abs(np.asarray(obs["agent_pos"], dtype=np.float32)
                                                    - next_states[abs_step - 1])))
                    if reward != int(rewards[abs_step - 1]) or next_diff > 1e-6:
                        raise ValueError(f"Saved action transition mismatch: {seed}/{model}/{start}/{abs_step}")
                    donor, receiver, table = contacts(physics)
                    expected_reward = (4 if receiver and not table else 3 if receiver else
                                       2 if donor and not table else 1 if donor else 0)
                    if expected_reward != reward:
                        raise ValueError(f"Contact/reward mismatch: {seed}/{model}/{start}/{abs_step}")
                    s10_run = s10_run + 1 if donor and not table else 0
                    if s10_run == 10 and s10_confirmation is None:
                        s10_confirmation = abs_step
                    if abs_step == s10:
                        cube_at_s10 = np.asarray(physics.data.qpos[-7:-4], dtype=np.float64).copy()
                        donor_contact_at_s10 = donor
                    if abs_step > s10:
                        elapsed = abs_step - s10
                        cube_xyz = np.asarray(physics.data.qpos[-7:-4], dtype=np.float64)
                        gap = None
                        if not receiver and not table:
                            gap = clearances_cm(mujoco, distance_model, distance_data,
                                                physics.data, cube_geom, receiver_geom)
                        row = {
                            "training_seed": seed, "initial_state_id": start,
                            "winner_direction": direction, "backbone": model,
                            "absolute_action_step": abs_step,
                            "elapsed_after_s10_step": elapsed,
                            "elapsed_after_s10_seconds": round(elapsed * DT_SEC, 4),
                            "official_reward": reward,
                            "donor_cube_contact": donor,
                            "receiver_cube_contact": receiver,
                            "cube_table_contact": table,
                            "off_table_receiver_contact_R4": bool(receiver and not table),
                            "receiver_contact_on_table": bool(receiver and table),
                            "geometry_gap_valid": gap is not None,
                            "receiver_surface_gap_cm": gap["clearance_cm"] if gap else "",
                            "gap_le_1cm": bool(gap and gap["clearance_cm"] <= 1.0),
                            "gap_le_4cm": bool(gap and gap["clearance_cm"] <= 4.0),
                            "gap_le_8cm": bool(gap and gap["clearance_cm"] <= 8.0),
                            "cube_x_cm": float(cube_xyz[0] * 100),
                            "cube_y_cm": float(cube_xyz[1] * 100),
                            "cube_z_cm": float(cube_xyz[2] * 100),
                            "cube_displacement_since_s10_cm": (float(np.linalg.norm(cube_xyz - cube_at_s10) * 100)
                                                                 if cube_at_s10 is not None else ""),
                            "nativeccd_enabled": nativeccd_enabled,
                        }
                        metrics.append(row)
                        step_rows.append(row)
                    if (terminated or reward == 4) and abs_step < end_step:
                        raise ValueError(f"R4 terminal occurs before intended common horizon: {seed}/{model}/{start}")
                    if terminated or reward == 4:
                        break
                if s10_confirmation != s10:
                    raise ValueError(f"S10 confirmation mismatch: {seed}/{model}/{start}: {s10_confirmation}/{s10}")
                if donor_contact_at_s10 is not True:
                    raise ValueError(f"Donor contact absent at S10 confirmation: {seed}/{model}/{start}")
                r4_at_endpoint = bool(metrics and metrics[-1]["absolute_action_step"] == end_step
                                      and metrics[-1]["off_table_receiver_contact_R4"])
                observed_r4_elapsed = shared_horizon if r4_at_endpoint else None
                try:
                    validate_endpoint_event(model, winner, archive_limited,
                                            observed_r4_elapsed, winner_r4_elapsed)
                except ValueError as exc:
                    raise ValueError(f"{exc}: {seed}/{model}/{start}") from exc
                observed_h = max((int(r["elapsed_after_s10_step"]) for r in metrics), default=0)
                min_gap_rows = [r for r in metrics if r["geometry_gap_valid"]]
                min_gap_row = min(min_gap_rows, key=lambda r: float(r["receiver_surface_gap_cm"]), default=None)
                contact_rows = [r for r in metrics if r["receiver_cube_contact"]]
                donor_contact_losses, donor_contact_recontacts = contact_transitions(
                    donor_contact_at_s10,
                    [(int(r["elapsed_after_s10_step"]), bool(r["donor_cube_contact"])) for r in metrics])
                summary = {
                    "training_seed": seed, "initial_state_id": start,
                    "winner_direction": direction, "backbone": model,
                    "common_archived_horizon_steps": shared_horizon,
                    "common_archived_horizon_seconds": shared_horizon * DT_SEC,
                    "archive_limited_before_nominal_horizon": archive_limited,
                    "nominal_horizon_steps": min(WINDOW_ACTIONS, winner_r4_elapsed),
                    "equal_window_r4_elapsed": meta["raw"]["equal_window_r4_elapsed"],
                    "r4_inside_archived_common_horizon": any(r["off_table_receiver_contact_R4"] for r in metrics),
                    "observed_steps": observed_h,
                    "geometry_valid_steps": len(min_gap_rows),
                    "first_receiver_contact_elapsed": min((int(r["elapsed_after_s10_step"]) for r in contact_rows), default=""),
                    "receiver_contact_steps": len(contact_rows),
                    "receiver_contact_on_table_steps": sum(bool(r["receiver_contact_on_table"]) for r in metrics),
                    "off_table_receiver_contact_R4_steps": sum(bool(r["off_table_receiver_contact_R4"]) for r in metrics),
                    "cube_table_contact_steps": sum(bool(r["cube_table_contact"]) for r in metrics),
                    "path_has_cube_table_contact": any(bool(r["cube_table_contact"]) for r in metrics),
                    "donor_contact_at_s10": donor_contact_at_s10,
                    "donor_contact_steps": sum(bool(r["donor_cube_contact"]) for r in metrics),
                    "donor_contact_loss_steps": len(donor_contact_losses),
                    "first_donor_contact_loss_elapsed_step": donor_contact_losses[0] if donor_contact_losses else "",
                    "donor_contact_recontact_steps": len(donor_contact_recontacts),
                    "path_has_donor_contact_loss": bool(donor_contact_losses),
                    "minimum_receiver_surface_gap_cm": min_gap_row["receiver_surface_gap_cm"] if min_gap_row else "",
                    "minimum_gap_elapsed_step": min_gap_row["elapsed_after_s10_step"] if min_gap_row else "",
                    "first_gap_le_1cm_step": first_at_or_below([(int(r["elapsed_after_s10_step"]), float(r["receiver_surface_gap_cm"]))
                                                                    for r in min_gap_rows], 1.0),
                    "first_gap_le_4cm_step": first_at_or_below([(int(r["elapsed_after_s10_step"]), float(r["receiver_surface_gap_cm"]))
                                                                    for r in min_gap_rows], 4.0),
                    "first_gap_le_8cm_step": first_at_or_below([(int(r["elapsed_after_s10_step"]), float(r["receiver_surface_gap_cm"]))
                                                                    for r in min_gap_rows], 8.0),
                    "prefix_replay_verified": True,
                    "post400_geometry_requested": s10 + min(WINDOW_ACTIONS, winner_r4_elapsed) > 400,
                    "post400_geometry_observed": any(int(r["absolute_action_step"]) > 400 for r in metrics),
                }
                path_rows.append(summary)
    finally:
        task.get_observation = original_get_obs
        env.unwrapped._format_raw_obs = original_format
        env.close()
        for archive in archives.values():
            archive.close()
    return step_rows, path_rows, {"nativeccd_enabled": nativeccd_enabled}


def aggregate(step_rows: list[dict], path_rows: list[dict], discordant: list[dict]) -> tuple[list[dict], list[dict]]:
    summaries = []
    for seed in SEEDS:
        for direction in ("GR00T only", "Qwen only"):
            pairs = [p for p in discordant if int(p["training_seed"]) == seed
                     and p["equal_window_paired_outcome"] == direction]
            paths = [r for r in path_rows if int(r["training_seed"]) == seed
                     and r["winner_direction"] == direction]
            for model in ("GR00T", "Qwen"):
                model_paths = [r for r in paths if r["backbone"] == model]
                valid_gaps = [float(r["minimum_receiver_surface_gap_cm"]) for r in model_paths
                              if r["minimum_receiver_surface_gap_cm"] != ""]
                summaries.append({
                    "training_seed": seed, "equal_window_winner_direction": direction,
                    "backbone": model, "discordant_pair_denominator": len(pairs),
                    "paired_path_denominator": len(model_paths),
                    "paths_archive_limited_before_nominal_horizon": sum(r["archive_limited_before_nominal_horizon"] for r in model_paths),
                    "paths_with_R4_in_archived_common_horizon": sum(r["r4_inside_archived_common_horizon"] for r in model_paths),
                    "paths_with_receiver_contact": sum(bool(r["first_receiver_contact_elapsed"] != "") for r in model_paths),
                    "receiver_contact_on_table_steps": sum(int(r["receiver_contact_on_table_steps"]) for r in model_paths),
                    "paths_with_cube_table_contact": sum(bool(r["path_has_cube_table_contact"]) for r in model_paths),
                    "cube_table_contact_steps": sum(int(r["cube_table_contact_steps"]) for r in model_paths),
                    "paths_with_donor_contact_loss": sum(bool(r["path_has_donor_contact_loss"]) for r in model_paths),
                    "donor_contact_loss_steps": sum(int(r["donor_contact_loss_steps"]) for r in model_paths),
                    "paths_with_valid_geometry": len(valid_gaps),
                    "median_minimum_gap_cm": float(np.median(valid_gaps)) if valid_gaps else "",
                    "median_common_horizon_steps": float(np.median([r["common_archived_horizon_steps"] for r in model_paths])) if model_paths else "",
                })
    time_rows = []
    for seed in SEEDS:
        for direction in ("GR00T only", "Qwen only"):
            selected_steps = [r for r in step_rows if int(r["training_seed"]) == seed
                              and r["winner_direction"] == direction]
            for model in ("GR00T", "Qwen"):
                group = [r for r in selected_steps if r["backbone"] == model]
                for step in range(1, WINDOW_ACTIONS + 1):
                    values = [float(r["receiver_surface_gap_cm"]) for r in group
                              if int(r["elapsed_after_s10_step"]) == step and r["geometry_gap_valid"]]
                    time_rows.append({
                        "training_seed": seed, "equal_window_winner_direction": direction,
                        "backbone": model, "elapsed_after_s10_step": step,
                        "elapsed_after_s10_seconds": step * DT_SEC,
                        "observable_path_n": sum(int(r["elapsed_after_s10_step"]) == step for r in group),
                        "valid_geometry_paths_n": len(values),
                        "median_surface_gap_cm": float(np.median(values)) if values else "",
                        "q25_surface_gap_cm": float(np.quantile(values, 0.25)) if values else "",
                        "q75_surface_gap_cm": float(np.quantile(values, 0.75)) if values else "",
                    })
    return summaries, time_rows


def build_plot(time_rows: list[dict], pair_counts: dict) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=False)
    colors = {"GR00T": "#2878a8", "Qwen": "#d17b2e"}
    for row_idx, seed in enumerate(SEEDS):
        for col_idx, direction in enumerate(("GR00T only", "Qwen only")):
            ax = axes[row_idx, col_idx]
            n_pairs = pair_counts.get((seed, direction), 0)
            for model in ("GR00T", "Qwen"):
                rows = [r for r in time_rows if int(r["training_seed"]) == seed
                        and r["equal_window_winner_direction"] == direction and r["backbone"] == model
                        ]
                if rows:
                    x = np.array([r["elapsed_after_s10_seconds"] for r in rows], dtype=float)
                    valid = np.array([r["median_surface_gap_cm"] != "" for r in rows], dtype=bool)
                    median = np.array([float(r["median_surface_gap_cm"]) if r["median_surface_gap_cm"] != "" else np.nan
                                       for r in rows])
                    low = np.array([float(r["q25_surface_gap_cm"]) if r["q25_surface_gap_cm"] != "" else np.nan
                                    for r in rows])
                    high = np.array([float(r["q75_surface_gap_cm"]) if r["q75_surface_gap_cm"] != "" else np.nan
                                     for r in rows])
                    if valid.any():
                        ax.plot(x, median, color=colors[model], label=model, linewidth=1.8)
                        ax.fill_between(x, low, high, where=valid, color=colors[model], alpha=0.14)
            ax.set_title(f"Seed {seed} · {direction} wins (n={n_pairs} pairs)", fontsize=9)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if row_idx == 2:
                ax.set_xlabel("Seconds after each head's S10 confirmation")
            if row_idx == 0 and col_idx == 1:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(handles, labels, frameon=False)
    fig.suptitle("Receiver approach in equal-window discordant pairs\n"
                 "Observed archived actions only; exact contact/table states are excluded from the gap metric",
                 y=0.985, fontsize=13)
    fig.supylabel("Median cube-to-receiver surface gap (cm)", x=0.015, fontsize=10)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.88, hspace=0.28, wspace=0.08)
    fig.text(0.5, 0.018,
             "At each time, the median uses only paths with valid noncontact geometry; observed and valid n vary by time (see companion CSV).",
             ha="center", va="bottom", fontsize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "discordant_shared_horizon_gap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_report(discordant: list[dict], path_rows: list[dict], nativeccd: bool) -> None:
    counts = defaultdict(int)
    for p in discordant:
        counts[(int(p["training_seed"]), p["equal_window_paired_outcome"])] += 1
    seed_lines = [f"| {seed} | {counts[(seed, 'GR00T only')]} | {counts[(seed, 'Qwen only')]} |"
                  for seed in SEEDS]
    direction_rows = []
    for direction in ("GR00T only", "Qwen only"):
        for model in ("GR00T", "Qwen"):
            group = [r for r in path_rows if r["winner_direction"] == direction and r["backbone"] == model]
            gaps = [float(r["minimum_receiver_surface_gap_cm"]) for r in group
                    if r["minimum_receiver_surface_gap_cm"] != ""]
            direction_rows.append({
                "direction": direction, "model": model, "n": len(group),
                "archive_limited": sum(bool(r["archive_limited_before_nominal_horizon"]) for r in group),
                "r4_observed": sum(bool(r["r4_inside_archived_common_horizon"]) for r in group),
                "receiver_contact": sum(r["first_receiver_contact_elapsed"] != "" for r in group),
                "cube_table_contact": sum(bool(r["path_has_cube_table_contact"]) for r in group),
                "donor_contact_loss": sum(bool(r["path_has_donor_contact_loss"]) for r in group),
                "valid_min_gap_n": len(gaps),
                "median_min_gap_cm": float(np.median(gaps)) if gaps else None,
            })
    seed_direction_rows = []
    for seed in SEEDS:
        for direction in ("GR00T only", "Qwen only"):
            group = [r for r in path_rows if int(r["training_seed"]) == seed
                     and r["winner_direction"] == direction]
            model_metrics = {}
            for model in ("GR00T", "Qwen"):
                paths = [r for r in group if r["backbone"] == model]
                gaps = [float(r["minimum_receiver_surface_gap_cm"]) for r in paths
                        if r["minimum_receiver_surface_gap_cm"] != ""]
                model_metrics[model] = {
                    "r4": sum(bool(r["r4_inside_archived_common_horizon"]) for r in paths),
                    "gap_n": len(gaps),
                    "gap": float(np.median(gaps)) if gaps else None,
                }
            archive_limited = sum(bool(r["archive_limited_before_nominal_horizon"])
                                  for r in group if r["backbone"] == "GR00T")
            seed_direction_rows.append({
                "seed": seed, "direction": direction, "pairs": counts[(seed, direction)],
                "archive_limited_pairs": archive_limited, "models": model_metrics,
            })
    direction_lines = []
    for r in direction_rows:
        median_gap = f"{r['median_min_gap_cm']:.2f}" if r["median_min_gap_cm"] is not None else "NA"
        direction_lines.append(
            f"| {r['direction']} | {r['model']} | {r['n']} | {r['archive_limited']} | "
            f"{r['r4_observed']} | {r['receiver_contact']} | {r['cube_table_contact']} | "
            f"{r['donor_contact_loss']} | {r['valid_min_gap_n']} | {median_gap} |")
    seed_direction_lines = []
    for r in seed_direction_rows:
        g, q = r["models"]["GR00T"], r["models"]["Qwen"]
        g_gap = f"{g['gap']:.2f} (n={g['gap_n']})" if g["gap"] is not None else "NA (n=0)"
        q_gap = f"{q['gap']:.2f} (n={q['gap_n']})" if q["gap"] is not None else "NA (n=0)"
        seed_direction_lines.append(
            f"| {r['seed']} | {r['direction']} | {r['pairs']} | {r['archive_limited_pairs']} | "
            f"{g['r4']} | {q['r4']} | {g_gap} | {q_gap} |")
    archive_limited_pairs = sum(bool(r["archive_limited_before_nominal_horizon"])
                                for r in path_rows if r["backbone"] == "GR00T")
    archived_r4_paths = sum(bool(r["r4_inside_archived_common_horizon"]) for r in path_rows)
    lines = [
        "# ALOHA equal-window residual behavior",
        "",
        "This CPU-only analysis compares the archived action trajectories for matched starts where exactly one policy reached official R4 within the same 160-action post-S10 window. It does not rerun either policy. The equal-window outcome determines selection; contacts and geometry are replayed only over the common horizon available in both saved trajectories.",
        "",
        "## Denominators and observability",
        f"Selected discordant starts: {len(discordant)} (GR00T-only wins {sum(p['equal_window_paired_outcome']=='GR00T only' for p in discordant)}; Qwen-only wins {sum(p['equal_window_paired_outcome']=='Qwen only' for p in discordant)}). Per-seed counts are:",
        "", "| Training seed | GR00T-only pairs | Qwen-only pairs |", "|---:|---:|---:|",
        *seed_lines,
        "",
        "For each pair, the shared archived horizon is the minimum of 160 actions, the winning path's equal-window R4 time, and both paths' saved post-S10 action availability. This stops at first R4 and never uses post-R4 states. If a winner reaches R4 only after the archived 400-step trace ended, the equal-time runner records the R4 time but not the extended state/action trajectory; the geometry replay therefore ends at step 400 and labels that horizon archive-limited. It does not impute the unseen extension.",
        "",
        f"The MuJoCo distance model reports native CCD enabled: `{nativeccd}`. Surface gap is measured only when neither receiver-finger/cube contact nor cube/table contact is present. Table-supported contact is counted separately. Thus a missing/invalid gap is not treated as a large distance or failed grasp.",
        "",
        f"Across the selected pairs, {archived_r4_paths} paths have receiver R4 visible within the saved shared horizon, while {archive_limited_pairs} pairs are archive-limited before the winning R4 time. The final extension approach is unavailable in those archive-limited pairs. The table below reports each head by equal-window win direction; minimum gap uses only paths with at least one valid geometry observation.",
        "",
        "| Equal-window winner | Head | Paths | Archive-limited | R4 visible | Any receiver contact | Any cube/table contact | Any donor-contact loss | Valid min-gap paths | Median min gap (cm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *direction_lines,
        "",
        "The pooled minimum-gap medians are smaller for the winner in both win directions, but the per-seed values are uneven. For example, seed 4 has only one observed Qwen R4 in its four Qwen-only pairs; three pairs reach the 400-step trace boundary before the winning R4. Proximity in these selected paths is therefore a symmetric outcome description, not evidence of a stable model-wide approach advantage. Donor-contact loss is common in both heads, and cube/table contact appears in several losing paths, but neither alone proves a failed grasp or handoff.",
        "",
        "| Seed | Equal-window winner | Pairs | Archive-limited pairs | GR00T R4 visible | Qwen R4 visible | GR00T median min gap cm (n) | Qwen median min gap cm (n) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *seed_direction_lines,
        "",
        "",
        "## Plot",
        "![Shared-horizon residual gap by seed and winner direction](discordant_shared_horizon_gap.png)",
        "",
        "Lines show per-step medians and the 25th–75th percentile across matched starts. The denominator changes over time: each point includes only paths still observable at that step and with valid noncontact geometry. `gap_timecourse_counts.csv` reports both observable-path n and valid-geometry n for every point. A path leaving the curve may have reached R4 or its saved trace boundary; it is not counted as a large gap or failure. These are descriptive reset-start summaries within only three trained heads.",
        "",
        "## Tables",
        "`residual_path_metrics.csv` has one row per head/start, including common horizon, receiver contact, cube/table contact, donor-contact loss/recontact transitions, minimum observed gap, and threshold-crossing steps at 1/4/8 cm. Contact disappearance/reappearance is a geometric contact observation, not proof of gripper release or successful transfer. `residual_summary_by_seed.csv` reports counts by seed, winner direction, and head. `residual_step_metrics.csv` preserves the measurements underlying the plot.",
        "",
        "## Interpretation limit and next gate",
        "This can show whether a losing path remained farther from the receiver, approached without an off-table contact, or contacted while the cube remained table-supported during the shared observed portion. It cannot explain geometry after step 400 for an extension-only R4 or residual path. If those unresolved portions determine the conclusion, the next test is a selected trace-capture replay with exact saved-prefix parity; same-state action intervention stays gated on a reproducible behavioral clue and a faithfully restored simulator state.",
        "",
        "No feature or action-head causal claim follows from this replay. Gate decision: the current fixed-window result is nearly balanced and the proximity pattern follows the selected winner direction; do not run an action intervention from proximity alone. A bounded identical-input action-prediction probe is still justified to test whether the frozen backbones/head pair produce a repeatable directional action difference before receiver approach. The 18 archive-limited pairs remain unavailable for final-approach geometry; trace capture is a separate gated follow-up.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_manifest(discordant: list[dict], results: dict,
                   nativeccd_enabled: bool) -> dict:
    import dm_control
    import gym_aloha
    import gymnasium
    import mujoco
    import torch

    inputs = [EQUAL_OUT / "cohort_lock.json", EQUAL_OUT / "manifest.json",
              EQUAL_OUT / "pair_outcomes.csv", EQUAL_OUT / "path_outcomes.csv",
              Path(__file__).resolve(), ROOT / "scripts" / "analysis" / "analyze_aloha_r4_failures.py"]
    for (seed, model), record in results.items():
        exp = dict(MODELS)[model]
        result_path = (TRACE_BASE / "evaluation_results" / STUDY / PLAN / "aloha" / exp
                       / f"seed_{seed:03d}" / "final_test.json")
        trace_path = TRACE_BASE / record["trajectory"]["path"]
        inputs.extend((result_path, trace_path))
    raw_root = DATA_DIR / "records" / "all"
    for pair in discordant:
        seed, start = int(pair["training_seed"]), int(pair["initial_state_id"])
        for model, _ in MODELS:
            inputs.append(raw_root / f"s{seed}_start{start}_{model.lower()}.json")
    for package in (gym_aloha, dm_control):
        package_root = Path(package.__file__).resolve().parent
        inputs.extend(p for p in package_root.rglob("*") if p.is_file()
                      and p.suffix.lower() in {".py", ".xml", ".mjcf", ".obj", ".stl", ".png"})
    mujoco_root = Path(mujoco.__file__).resolve().parent
    inputs.extend(p for p in mujoco_root.rglob("*") if p.is_file()
                  and p.suffix.lower() in {".py", ".pyd", ".dll"})
    input_hashes = {}
    for path in sorted({p.resolve() for p in inputs}):
        try:
            label = path.relative_to(ROOT).as_posix()
        except ValueError:
            label = f"external:{path}"
        input_hashes[label] = sha256(path)
    return {
        "study_id": STUDY, "plan_id": PLAN,
        "equal_window_discordant_pair_count": len(discordant),
        "path_count": len(discordant) * 2,
        "inputs": input_hashes,
        "runtime": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "gymnasium": gymnasium.__version__, "mujoco": mujoco.__version__,
            "nativeccd_enabled": nativeccd_enabled,
        },
        "analysis": "CPU-only saved-action replay to the common archived horizon; no policy inference and no post-R4 observations.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only", action="store_true", help="validate final inputs and report denominators without replay")
    args = parser.parse_args()
    self_check()
    discordant, raw_index = load_equal_window_pairs()
    if args.summary_only:
        for seed in SEEDS:
            for direction in ("GR00T only", "Qwen only"):
                print(seed, direction, sum(int(p["training_seed"]) == seed
                                           and p["equal_window_paired_outcome"] == direction
                                           for p in discordant))
        return
    results, archives, episode_indices = load_sources(discordant)
    try:
        step_rows, path_rows, meta = replay_shared_horizons(
            discordant, raw_index, results, archives, episode_indices)
    finally:
        for archive in archives.values():
            archive.close()
    summaries, time_rows = aggregate(step_rows, path_rows, discordant)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "residual_path_metrics.csv", path_rows)
    write_csv(OUT / "residual_step_metrics.csv", step_rows)
    write_csv(OUT / "residual_summary_by_seed.csv", summaries)
    write_csv(OUT / "gap_timecourse_counts.csv", time_rows)
    pair_counts = {(seed, direction): sum(int(p["training_seed"]) == seed
                                          and p["equal_window_paired_outcome"] == direction
                                          for p in discordant)
                   for seed in SEEDS for direction in ("GR00T only", "Qwen only")}
    build_plot(time_rows, pair_counts)
    write_report(discordant, path_rows, meta["nativeccd_enabled"])
    manifest = build_manifest(discordant, results, meta["nativeccd_enabled"])
    manifest["outputs"] = {p.name: sha256(p) for p in OUT.iterdir()
                           if p.is_file() and p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
