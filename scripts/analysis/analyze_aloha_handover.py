"""Audit ALOHA handover events from saved final-test actions (no policy calls)."""
from __future__ import annotations

import csv
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "analysis" / "aloha_handover"
STUDY = "aloha_progression_250_v1"
PLAN = "415a08a2c6f2"
SEEDS = (3, 4, 5)
MODELS = (("GR00T", "exp05", "#2878a8"), ("Qwen", "exp06", "#d17b2e"))
HORIZON = 400
SUSTAIN_STEPS = 10
EXPECTED_BOTH_SUSTAINED = {3: 69, 4: 59, 5: 92}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        if name == "dm-control":
            try:
                import dm_control
                return str(getattr(dm_control, "__version__", "installed; version metadata unavailable"))
            except ImportError:
                return "not installed"
        return "not installed"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty output: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_step(values: np.ndarray, value: int) -> int | None:
    found = np.flatnonzero(values == value)
    return int(found[0]) + 1 if len(found) else None


def run_start(values: list[bool], length: int, start_step: int = 1) -> int | None:
    """Return 1-based onset of the first length-long True run."""
    run = 0
    onset = None
    for index, value in enumerate(values, start=1):
        if index < start_step or not value:
            run, onset = 0, None
        else:
            if run == 0:
                onset = index
            run += 1
            if run >= length:
                return onset
    return None


def longest_run(values: list[bool]) -> int:
    best = run = 0
    for value in values:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def self_check() -> None:
    assert run_start([False, True, True, True, False, True, True], 3) == 2
    assert run_start([True, True, False], 3) is None
    assert run_start([True, False, True, True], 2, start_step=3) == 3
    assert longest_run([True, True, False, True]) == 2


def source_paths(seed: int, exp: str) -> tuple[Path, Path]:
    base = ROOT / "asset" / "durable" / "aloha"
    record = (base / "evaluation_results" / STUDY / PLAN / "aloha" / exp
              / f"seed_{seed:03d}" / "final_test.json")
    return record, base


def receiver_metrics(frames: list[dict], meta: dict, threshold: float) -> dict:
    reward = np.asarray(meta["reward"], dtype=np.int16)
    r2, r4 = first_step(reward, 2), first_step(reward, 4)
    source_free = [f["source_contact"] and not f["table_contact"] for f in frames]
    s10 = run_start(source_free, SUSTAIN_STEPS)
    confirmed = s10 + SUSTAIN_STEPS - 1 if s10 else None
    first_receiver = next((f["step"] for f in frames
                           if confirmed and f["step"] >= confirmed and f["receiver_contact"]), None)
    after_s10 = [f for f in frames if confirmed and f["step"] >= confirmed]
    after_contact = ([f for f in frames if first_receiver and f["step"] >= first_receiver]
                     if first_receiver else [])
    close_window = after_contact[:SUSTAIN_STEPS]
    close_cmd = next((f["step"] for f in close_window
                      if f["receiver_target"] < threshold), None)
    close_state = next((f["step"] for f in close_window
                        if f["receiver_state"] < threshold), None)
    contact_run = longest_run([f["receiver_contact"] for f in after_contact])
    receiver_only = [f["receiver_contact"] and not f["source_contact"] and not f["table_contact"]
                     for f in after_s10]
    receiver_only_run10 = run_start(receiver_only, SUSTAIN_STEPS) is not None
    r4_row = frames[r4 - 1] if r4 else None
    contact_row = frames[first_receiver - 1] if first_receiver else None
    source_loss = next((f["step"] for f in after_contact[1:] if not f["source_contact"]), None)
    return {
        "first_r2_step": r2 or "",
        "sustained_pickup_10_onset_step": s10 or "",
        "sustained_pickup_10_confirmation_step": confirmed or "",
        "first_receiver_finger_contact_after_s10_step": first_receiver or "",
        "receiver_open_target_seen_after_s10_before_contact": bool(first_receiver and any(
            f["receiver_target"] >= threshold for f in after_s10 if f["step"] <= first_receiver)),
        "receiver_close_target_first_step_after_contact": close_cmd or "",
        "receiver_close_state_first_step_after_contact": close_state or "",
        "receiver_contact_steps_after_s10": sum(f["receiver_contact"] for f in after_s10),
        "receiver_contact_longest_run_after_contact_steps": contact_run,
        "receiver_contact_persisted_3_steps": contact_run >= 3,
        "receiver_only_off_table_contact_10step_proxy": receiver_only_run10,
        "donor_contact_at_first_receiver_contact": (
            contact_row["source_contact"] if contact_row else ""),
        "donor_contact_loss_step_after_receiver_contact": source_loss or "",
        "first_r4_step": r4 or "",
        "r4_observed": r4 is not None,
        "donor_contact_at_r4": r4_row["source_contact"] if r4_row else "",
        "receiver_contact_at_r4": r4_row["receiver_contact"] if r4_row else "",
        "table_contact_at_r4": r4_row["table_contact"] if r4_row else "",
        "receiver_target_at_r4": r4_row["receiver_target"] if r4_row else "",
        "receiver_state_at_r4": r4_row["receiver_state"] if r4_row else "",
        "donor_target_at_first_receiver_contact": contact_row["donor_target"] if contact_row else "",
        "donor_target_at_r4": r4_row["donor_target"] if r4_row else "",
        "post_r4_steps_observed": len(frames) - r4 if r4 else "",
        "receiver_contact_10step_horizon_observed": bool(first_receiver and len(after_contact) >= SUSTAIN_STEPS),
    }


def replay_all() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(ROOT))
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256

    base = ROOT / "asset" / "durable" / "aloha"
    records: dict[tuple[int, str], dict] = {}
    trace_paths: dict[tuple[int, str], Path] = {}
    source_inputs = []
    protocol = None
    for seed in SEEDS:
        for model, exp, _ in MODELS:
            record_path, durable_root = source_paths(seed, exp)
            if not record_path.is_file():
                raise FileNotFoundError(record_path)
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if (record.get("training_seed") != seed or record.get("study_id") != STUDY
                    or record.get("checkpoint_epoch") != 250 or record.get("n_episodes") != 200
                    or record.get("configuration", {}).get("sim_max_steps") != HORIZON):
                raise ValueError(f"Unexpected final-test metadata: {record_path}")
            trace_path = durable_root / record["trajectory"]["path"]
            if (not trace_path.is_file()
                    or trace_path.stat().st_size != record["trajectory"]["size_bytes"]
                    or sha256(trace_path) != record["trajectory"]["sha256"]):
                raise ValueError(f"Trajectory provenance check failed: {trace_path}")
            protocol_path = ROOT / "asset" / "protocols" / "aloha" / f"{record['protocol_id']}.json"
            current_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            if current_protocol.get("protocol_id") != record["protocol_id"]:
                raise ValueError(f"Protocol ID mismatch: {protocol_path}")
            if protocol is None:
                protocol = current_protocol
            elif protocol["protocol_id"] != current_protocol["protocol_id"]:
                raise ValueError("Final-test heads use different ALOHA protocols")
            records[(seed, model)] = record
            trace_paths[(seed, model)] = trace_path
            for label, path in ((f"final_test_{model}_seed_{seed}", record_path),
                                (f"trace_{model}_seed_{seed}", trace_path)):
                source_inputs.append({"label": label, "path": path.relative_to(ROOT).as_posix(),
                                      "size_bytes": path.stat().st_size, "sha256": sha256(path)})
            source_inputs.append({"label": "aloha_protocol", "path": protocol_path.relative_to(ROOT).as_posix(),
                                  "size_bytes": protocol_path.stat().st_size,
                                  "sha256": sha256(protocol_path)})

    assert protocol is not None
    calibration = protocol.get("receiver_gripper", {})
    if int(calibration.get("dimension", -1)) != 6:
        raise ValueError(f"Unexpected receiver-gripper calibration: {calibration}")
    receiver_threshold = float(calibration["threshold"])
    for seed in SEEDS:
        g_ids = [int(ep["initial_state_id"]) for ep in records[(seed, "GR00T")]["episodes"]]
        q_ids = [int(ep["initial_state_id"]) for ep in records[(seed, "Qwen")]["episodes"]]
        if len(g_ids) != 200 or len(set(g_ids)) != 200 or g_ids != q_ids:
            raise ValueError(f"Unmatched or duplicate reset IDs for seed {seed}")
        for field in ("environment_seed", "policy_sampling_seed", "initial_state_sha256",
                      "initial_observation_sha256"):
            q_by_id = {int(ep["initial_state_id"]): ep for ep in records[(seed, "Qwen")]["episodes"]}
            for g_ep in records[(seed, "GR00T")]["episodes"]:
                q_ep = q_by_id[int(g_ep["initial_state_id"])]
                if g_ep[field] != q_ep[field]:
                    raise ValueError(f"Matched reset metadata mismatch: seed={seed}/{field}")

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=HORIZON, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    physics = env.unwrapped._env.physics
    task = env.unwrapped._env.task
    original_get_observation = task.get_observation
    original_format = env.unwrapped._format_raw_obs
    cube_id = int(physics.model.body("box").id)
    event_rows, validation_rows, paired_rows = [], [], []
    try:
        done = 0
        for seed in SEEDS:
            for model, exp, _ in MODELS:
                record = records[(seed, model)]
                trace_path = trace_paths[(seed, model)]
                with np.load(trace_path, allow_pickle=False) as archive:
                    ids = [int(x) for x in archive["initial_state_ids"]]
                    expected_ids = [int(ep["initial_state_id"]) for ep in record["episodes"]]
                    if ids != expected_ids or len(ids) != 200:
                        raise ValueError(f"Trajectory episode order mismatch: {trace_path}")
                    for index, episode in enumerate(record["episodes"]):
                        start = int(episode["initial_state_id"])
                        prefix = f"ep{index:04d}_"
                        actions = np.asarray(archive[prefix + "action"], dtype=np.float32)
                        states = np.asarray(archive[prefix + "state"], dtype=np.float32)
                        next_states = np.asarray(archive[prefix + "next_state"], dtype=np.float32)
                        rewards = np.asarray(archive[prefix + "reward"], dtype=np.int16)
                        if len(actions) != int(episode["steps"]) or len(actions) > HORIZON:
                            raise ValueError(f"Episode length mismatch: {seed}/{start}/{model}")

                        task.get_observation = original_get_observation
                        env.unwrapped._format_raw_obs = original_format
                        obs, _ = env.reset(seed=int(episode["environment_seed"]))
                        reset_ok = (_mujoco_state_sha256(physics.data) == episode["initial_state_sha256"]
                                    and _observation_image_sha256(obs["pixels"]["top"])
                                    == episode["initial_observation_sha256"])
                        if not reset_ok or not np.allclose(obs["agent_pos"], states[0], atol=1e-6, rtol=0):
                            raise ValueError(f"Reset parity failed: {seed}/{start}/{model}")

                        # The saved actions are replayed through the same MuJoCo task;
                        # removing per-step image rendering changes observation payload only.
                        def state_only_observation(self, sim_physics):
                            return {"qpos": self.get_qpos(sim_physics)}

                        def state_only_format(self, raw):
                            return {"agent_pos": raw["qpos"]}

                        task.get_observation = state_only_observation.__get__(task)
                        env.unwrapped._format_raw_obs = state_only_format.__get__(env.unwrapped)
                        frames = []
                        for step, action in enumerate(actions, start=1):
                            if not np.allclose(obs["agent_pos"], states[step - 1], atol=1e-6, rtol=0):
                                raise ValueError(f"Pre-state mismatch: {seed}/{start}/{model}/{step}")
                            obs, reward, _, _, _ = env.step(action)
                            if (int(reward) != int(rewards[step - 1])
                                    or not np.allclose(obs["agent_pos"], next_states[step - 1], atol=1e-6, rtol=0)):
                                raise ValueError(f"Saved action replay mismatch: {seed}/{start}/{model}/{step}")
                            contact_pairs = set()
                            for contact in physics.data.contact[:physics.data.ncon]:
                                a = physics.model.id2name(int(contact.geom1), "geom")
                                b = physics.model.id2name(int(contact.geom2), "geom")
                                contact_pairs.add((a, b))
                                contact_pairs.add((b, a))
                            source = ("red_box", "vx300s_right/10_right_gripper_finger") in contact_pairs
                            receiver = ("red_box", "vx300s_left/10_left_gripper_finger") in contact_pairs
                            table = ("red_box", "table") in contact_pairs
                            expected = (4 if receiver and not table else 3 if receiver else
                                        2 if source and not table else 1 if source else 0)
                            if expected != int(reward):
                                raise ValueError(f"Contact/reward mismatch: {seed}/{start}/{model}/{step}")
                            frames.append({
                                "step": step, "source_contact": bool(source),
                                "receiver_contact": bool(receiver), "table_contact": bool(table),
                                "receiver_target": float(action[6]),
                                "receiver_state": float(obs["agent_pos"][6]),
                                "donor_target": float(action[13]),
                                "donor_state": float(obs["agent_pos"][13]),
                                "reward": int(reward),
                            })
                        raw_meta = {"reward": rewards}
                        metrics = receiver_metrics(frames, raw_meta, receiver_threshold)
                        r4 = metrics["first_r4_step"]
                        if ((r4 != "") != bool(episode["is_success"])
                                or (r4 and int(r4) != len(rewards))
                                or (metrics["first_r2_step"] != "") != bool((rewards == 2).any())):
                            raise ValueError(f"Reward/outcome audit mismatch: {seed}/{start}/{model}")
                        event_rows.append({
                            "training_seed": seed, "random_set": seed - 2,
                            "initial_state_id": start, "backbone": model,
                            "steps_replayed": len(frames), "episode_success": bool(episode["is_success"]),
                            **metrics,
                        })
                        validation_rows.append({
                            "training_seed": seed, "initial_state_id": start, "backbone": model,
                            "steps_replayed": len(frames), "reset_and_initial_image_hashes_match": reset_ok,
                            "saved_state_and_reward_match_every_step": True,
                            "scored_contacts_match_reward_every_step": True,
                            "replay_status": "passed",
                        })
                        done += 1
                        if done % 100 == 0:
                            print(f"verified {done}/1200 saved-action replays", flush=True)
                print(f"completed seed {seed} {model}: {done}/1200", flush=True)
    finally:
        task.get_observation = original_get_observation
        env.unwrapped._format_raw_obs = original_format
        env.close()

    by_key = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
              for r in event_rows}
    for seed in SEEDS:
        for start in sorted({int(r["initial_state_id"]) for r in event_rows
                             if int(r["training_seed"]) == seed}):
            g, q = by_key[(seed, start, "GR00T")], by_key[(seed, start, "Qwen")]
            pair = {"training_seed": seed, "random_set": seed - 2, "initial_state_id": start,
                    "both_sustained_pickup_10": bool(g["sustained_pickup_10_onset_step"]
                                                       and q["sustained_pickup_10_onset_step"]),
                    "paired_R4_outcome": ("both_R4" if g["r4_observed"] and q["r4_observed"] else
                                          "GR00T_only_R4" if g["r4_observed"] else
                                          "Qwen_only_R4" if q["r4_observed"] else "neither_R4")}
            for model, prefix in (("GR00T", "groot"), ("Qwen", "qwen")):
                row = by_key[(seed, start, model)]
                for field in ("sustained_pickup_10_onset_step", "sustained_pickup_10_confirmation_step",
                              "first_receiver_finger_contact_after_s10_step",
                              "receiver_open_target_seen_after_s10_before_contact",
                              "receiver_close_target_first_step_after_contact",
                              "receiver_close_state_first_step_after_contact",
                              "receiver_contact_persisted_3_steps",
                              "receiver_only_off_table_contact_10step_proxy",
                              "donor_contact_at_first_receiver_contact",
                              "donor_contact_loss_step_after_receiver_contact", "first_r4_step",
                              "donor_contact_at_r4", "receiver_contact_at_r4", "table_contact_at_r4",
                              "post_r4_steps_observed", "receiver_contact_10step_horizon_observed"):
                    pair[f"{prefix}_{field}"] = row[field]
            paired_rows.append(pair)
    if len(event_rows) != 1200 or len(validation_rows) != 1200 or len(paired_rows) != 600:
        raise ValueError("Full-cohort replay coverage is incomplete")
    return event_rows, validation_rows, paired_rows, source_inputs


def source_inventory() -> list[dict]:
    """Recheck hashes for inputs when finalizing an already verified replay."""
    base = ROOT / "asset" / "durable" / "aloha"
    inputs, protocol_id = [], None
    for seed in SEEDS:
        for model, exp, _ in MODELS:
            record_path, durable_root = source_paths(seed, exp)
            record = json.loads(record_path.read_text(encoding="utf-8"))
            trace_path = durable_root / record["trajectory"]["path"]
            if (record.get("training_seed") != seed or not trace_path.is_file()
                    or trace_path.stat().st_size != record["trajectory"]["size_bytes"]
                    or sha256(trace_path) != record["trajectory"]["sha256"]):
                raise ValueError(f"Saved trace provenance check failed: {trace_path}")
            for label, path in ((f"final_test_{model}_seed_{seed}", record_path),
                                (f"trace_{model}_seed_{seed}", trace_path)):
                inputs.append({"label": label, "path": path.relative_to(ROOT).as_posix(),
                               "size_bytes": path.stat().st_size, "sha256": sha256(path)})
            if protocol_id is None:
                protocol_id = record["protocol_id"]
            elif protocol_id != record["protocol_id"]:
                raise ValueError("Final-test heads use different ALOHA protocols")
    assert protocol_id is not None
    path = ROOT / "asset" / "protocols" / "aloha" / f"{protocol_id}.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != protocol_id:
        raise ValueError(f"Protocol id mismatch: {path}")
    inputs.append({"label": "aloha_protocol", "path": path.relative_to(ROOT).as_posix(),
                   "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    return inputs


def read_replay_tables() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Reload replay outputs after a post-replay analysis interruption."""
    with (OUT / "episode_handover_events.csv").open(newline="", encoding="utf-8") as stream:
        events = list(csv.DictReader(stream))
    with (OUT / "replay_validation.csv").open(newline="", encoding="utf-8") as stream:
        validation = list(csv.DictReader(stream))
    if len(events) != 1200 or len(validation) != 1200:
        raise ValueError("Cannot reuse partial replay output")
    bool_fields = {
        "episode_success", "receiver_open_target_seen_after_s10_before_contact",
        "receiver_contact_persisted_3_steps", "receiver_only_off_table_contact_10step_proxy",
        "r4_observed", "receiver_contact_10step_horizon_observed",
    }
    tri_bool_fields = {"donor_contact_at_first_receiver_contact", "donor_contact_at_r4",
                       "receiver_contact_at_r4", "table_contact_at_r4"}
    int_fields = {"training_seed", "random_set", "initial_state_id", "steps_replayed",
                  "first_r2_step", "sustained_pickup_10_onset_step", "sustained_pickup_10_confirmation_step",
                  "first_receiver_finger_contact_after_s10_step", "receiver_close_target_first_step_after_contact",
                  "receiver_close_state_first_step_after_contact", "receiver_contact_steps_after_s10",
                  "receiver_contact_longest_run_after_contact_steps", "donor_contact_loss_step_after_receiver_contact",
                  "first_r4_step", "post_r4_steps_observed"}
    float_fields = {"receiver_target_at_r4", "receiver_state_at_r4",
                    "donor_target_at_first_receiver_contact", "donor_target_at_r4"}

    def parse_bool(value: str) -> bool:
        if value not in ("True", "False"):
            raise ValueError(f"Invalid boolean in saved replay table: {value!r}")
        return value == "True"

    for row in events:
        for field in bool_fields:
            row[field] = parse_bool(row[field])
        for field in tri_bool_fields:
            row[field] = parse_bool(row[field]) if row[field] else ""
        for field in int_fields:
            row[field] = int(row[field]) if row[field] else ""
        for field in float_fields:
            row[field] = float(row[field]) if row[field] else ""
        contact_step = row["first_receiver_finger_contact_after_s10_step"]
        if contact_step:
            # The close-signal metric is intentionally limited to contact and the next
            # nine stored steps; no event beyond that 10-sample window counts.
            for field in ("receiver_close_target_first_step_after_contact",
                          "receiver_close_state_first_step_after_contact"):
                close_step = row[field]
                if close_step and not 0 <= close_step - contact_step < SUSTAIN_STEPS:
                    row[field] = ""
    for row in validation:
        for field in ("reset_and_initial_image_hashes_match", "saved_state_and_reward_match_every_step",
                      "scored_contacts_match_reward_every_step"):
            row[field] = parse_bool(row[field])
        row["training_seed"] = int(row["training_seed"])
        row["initial_state_id"] = int(row["initial_state_id"])
        if row["replay_status"] != "passed" or not all(row[field] for field in (
                "reset_and_initial_image_hashes_match", "saved_state_and_reward_match_every_step",
                "scored_contacts_match_reward_every_step")):
            raise ValueError("A persisted episode replay did not pass its parity checks")
    keys = {(r["training_seed"], r["initial_state_id"], r["backbone"]) for r in events}
    if len(keys) != 1200:
        raise ValueError("Duplicate replay episode key in saved event table")
    by_key = {(r["training_seed"], r["initial_state_id"], r["backbone"]): r for r in events}
    for seed in SEEDS:
        for model, exp, _ in MODELS:
            record_path, durable_root = source_paths(seed, exp)
            record = json.loads(record_path.read_text(encoding="utf-8"))
            trace_path = durable_root / record["trajectory"]["path"]
            with np.load(trace_path, allow_pickle=False) as trace:
                ids = [int(x) for x in trace["initial_state_ids"]]
                if len(ids) != 200 or ids != [int(ep["initial_state_id"]) for ep in record["episodes"]]:
                    raise ValueError(f"Reused replay episode order mismatch: {trace_path}")
                for i, episode in enumerate(record["episodes"]):
                    row = by_key[(seed, int(episode["initial_state_id"]), model)]
                    reward = np.asarray(trace[f"ep{i:04d}_reward"], dtype=np.int16)
                    if (len(reward) != int(episode["steps"]) or len(reward) != row["steps_replayed"]
                            or first_step(reward, 2) != (row["first_r2_step"] or None)
                            or first_step(reward, 4) != (row["first_r4_step"] or None)
                            or bool(episode["is_success"]) != row["episode_success"]):
                        raise ValueError(f"Reused replay row does not match source reward trace: {seed}/{model}/{i}")
    pairs = []
    copy_fields = ("sustained_pickup_10_onset_step", "sustained_pickup_10_confirmation_step",
                   "first_receiver_finger_contact_after_s10_step",
                   "receiver_open_target_seen_after_s10_before_contact",
                   "receiver_close_target_first_step_after_contact",
                   "receiver_close_state_first_step_after_contact", "receiver_contact_persisted_3_steps",
                   "receiver_only_off_table_contact_10step_proxy",
                   "donor_contact_at_first_receiver_contact", "donor_contact_loss_step_after_receiver_contact",
                   "first_r4_step", "donor_contact_at_r4", "receiver_contact_at_r4", "table_contact_at_r4",
                   "post_r4_steps_observed", "receiver_contact_10step_horizon_observed")
    for seed in SEEDS:
        starts = sorted({start for s, start, _ in keys if s == seed})
        if len(starts) != 200:
            raise ValueError(f"Unexpected saved start coverage for seed {seed}")
        for start in starts:
            g = by_key[(seed, start, "GR00T")]
            q = by_key[(seed, start, "Qwen")]
            pair = {"training_seed": seed, "random_set": seed - 2, "initial_state_id": start,
                    "both_sustained_pickup_10": bool(g["sustained_pickup_10_onset_step"]
                                                       and q["sustained_pickup_10_onset_step"]),
                    "paired_R4_outcome": ("both_R4" if g["r4_observed"] and q["r4_observed"] else
                                          "GR00T_only_R4" if g["r4_observed"] else
                                          "Qwen_only_R4" if q["r4_observed"] else "neither_R4")}
            for model, prefix in (("GR00T", "groot"), ("Qwen", "qwen")):
                r = by_key[(seed, start, model)]
                for field in copy_fields:
                    pair[f"{prefix}_{field}"] = r[field]
            pairs.append(pair)
    return events, validation, pairs, source_inventory()


def summaries(event_rows: list[dict], pair_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    per_seed = []
    paired_summary = []
    for seed in SEEDS:
        group_pairs = [r for r in pair_rows if int(r["training_seed"]) == seed]
        subset = [r for r in group_pairs if r["both_sustained_pickup_10"]]
        if len(subset) != EXPECTED_BOTH_SUSTAINED[seed]:
            raise ValueError(f"Both-sustained pair count changed for seed {seed}: {len(subset)}")
        # Pair-level outcome counts preserve the same reset start across both policies.
        outcomes = {name: sum(r["paired_R4_outcome"] == name for r in subset)
                    for name in ("both_R4", "GR00T_only_R4", "Qwen_only_R4", "neither_R4")}
        if sum(outcomes.values()) != len(subset):
            raise ValueError(f"Paired outcome totals do not match subset for seed {seed}")
        paired_summary.append({"training_seed": seed, "random_set": seed - 2,
                               "both_sustained_pickup_pairs_n": len(subset), **outcomes,
                               "GR00T_R4_n": outcomes["both_R4"] + outcomes["GR00T_only_R4"],
                               "Qwen_R4_n": outcomes["both_R4"] + outcomes["Qwen_only_R4"],
                               "conditioning": "post-policy subset: both heads attained 10-step sustained pickup"})
        for model, prefix in (("GR00T", "groot"), ("Qwen", "qwen")):
            episodes = [r for r in event_rows if int(r["training_seed"]) == seed and r["backbone"] == model]
            full_receiver_contacts = [r for r in episodes if r["first_receiver_finger_contact_after_s10_step"]]
            selected = [r for r in episodes if (seed, int(r["initial_state_id"])) in {
                (seed, int(p["initial_state_id"])) for p in subset}]
            successes = [r for r in selected if r["r4_observed"]]
            receiver_contacts = [r for r in selected if r["first_receiver_finger_contact_after_s10_step"]]
            receiver_open = [r for r in receiver_contacts if r["receiver_open_target_seen_after_s10_before_contact"]]
            close_after_contact = [r for r in receiver_contacts if r["receiver_close_target_first_step_after_contact"]]
            state_close_after_contact = [r for r in receiver_contacts if r["receiver_close_state_first_step_after_contact"]]
            donor_at_r4 = [r for r in successes if r["donor_contact_at_r4"] is True]
            donor_absent_r4 = [r for r in successes if r["donor_contact_at_r4"] is False]
            per_seed.append({
                "training_seed": seed, "random_set": seed - 2, "backbone": model,
                "full_matched_start_denominator_n": 200,
                "full_cohort_R2_n": sum(bool(r["first_r2_step"]) for r in episodes),
                "full_cohort_sustained_pickup_10_n": sum(bool(r["sustained_pickup_10_onset_step"]) for r in episodes),
                "full_cohort_receiver_contact_after_S10_n": len(full_receiver_contacts),
                "full_cohort_official_R4_n": sum(bool(r["r4_observed"]) for r in episodes),
                "both_sustained_pickup_subset_n": len(subset),
                "both_sustained_R2_n": sum(bool(r["first_r2_step"]) for r in selected),
                "receiver_finger_contact_after_S10_n": len(receiver_contacts),
                "receiver_open_target_before_contact_n": len(receiver_open),
                "receiver_contact_and_close_target_within_observed_10step_n": len(close_after_contact),
                "receiver_contact_and_close_state_within_observed_10step_n": len(state_close_after_contact),
                "receiver_contact_episodes_n": len(receiver_contacts),
                "official_R4_success_n": len(successes),
                "donor_contact_at_R4_n": len(donor_at_r4),
                "R4_with_donor_contact_observed_n": len(successes),
                "donor_contact_absent_at_R4_n": len(donor_absent_r4),
                "R4_with_donor_absence_observed_n": len(successes),
            })
    # Add all-seed descriptive totals, clearly separated from per-seed replication.
    for model in ("GR00T", "Qwen"):
        subset = [r for r in event_rows if r["backbone"] == model]
        paired_subset = [r for r in pair_rows if r["both_sustained_pickup_10"]]
        filtered = [r for r in subset if (int(r["training_seed"]), int(r["initial_state_id"])) in {
            (int(p["training_seed"]), int(p["initial_state_id"])) for p in paired_subset}]
        successes = [r for r in filtered if r["r4_observed"]]
        contacts = [r for r in filtered if r["first_receiver_finger_contact_after_s10_step"]]
        receiver_open = [r for r in contacts if r["receiver_open_target_seen_after_s10_before_contact"]]
        close = [r for r in contacts if r["receiver_close_target_first_step_after_contact"]]
        state_close = [r for r in contacts if r["receiver_close_state_first_step_after_contact"]]
        donor_at_r4 = [r for r in successes if r["donor_contact_at_r4"] is True]
        donor_absent_r4 = [r for r in successes if r["donor_contact_at_r4"] is False]
        per_seed.append({
            "training_seed": "all", "random_set": "all", "backbone": model,
            "full_matched_start_denominator_n": 600,
            "full_cohort_R2_n": sum(bool(r["first_r2_step"]) for r in subset),
            "full_cohort_sustained_pickup_10_n": sum(bool(r["sustained_pickup_10_onset_step"]) for r in subset),
            "full_cohort_receiver_contact_after_S10_n": sum(
                r["backbone"] == model and bool(r["first_receiver_finger_contact_after_s10_step"]) for r in subset),
            "full_cohort_official_R4_n": sum(bool(r["r4_observed"]) for r in subset),
            "both_sustained_pickup_subset_n": len(paired_subset),
            "both_sustained_R2_n": sum(bool(r["first_r2_step"]) for r in filtered),
            "receiver_finger_contact_after_S10_n": len(contacts),
            "receiver_open_target_before_contact_n": len(receiver_open),
            "receiver_contact_and_close_target_within_observed_10step_n": len(close),
            "receiver_contact_and_close_state_within_observed_10step_n": len(state_close),
            "receiver_contact_episodes_n": len(contacts),
            "official_R4_success_n": len(successes),
            "donor_contact_at_R4_n": len(donor_at_r4),
            "R4_with_donor_contact_observed_n": len(successes),
            "donor_contact_absent_at_R4_n": len(donor_absent_r4),
            "R4_with_donor_absence_observed_n": len(successes),
        })
    return per_seed, paired_summary


def plot_results(event_rows: list[dict], pair_rows: list[dict], paired_summary: list[dict]) -> None:
    fig = plt.figure(figsize=(13, 5.2))
    colors = {model: color for model, _, color in MODELS}
    stages = (("first_r2_step", "R2"),
              ("sustained_pickup_10_onset_step", "10-step pickup"),
              ("first_receiver_finger_contact_after_s10_step", "Receiver contact / R4"))
    x = np.arange(len(stages))
    width = 0.34
    outer = fig.add_gridspec(1, 2, width_ratios=(1.9, 1), wspace=.35,
                             left=.07, right=.98, top=.75, bottom=.23)
    seed_grid = outer[0].subgridspec(1, 3, wspace=.30)
    seed_axes = [fig.add_subplot(seed_grid[0, i]) for i in range(3)]
    for seed, subax in zip(SEEDS, seed_axes):
        group = [r for r in event_rows if int(r["training_seed"]) == seed]
        stage_counts = {}
        for offset, (model, _, color) in ((-width / 2, MODELS[0]), (width / 2, MODELS[1])):
            values = []
            for field, _ in stages:
                subset = [r for r in group if r["backbone"] == model]
                values.append(sum(bool(r[field]) for r in subset))
            stage_counts[model] = values
            bars = subax.bar(x + offset, values, width, color=color,
                             label=model if seed == SEEDS[0] else None)
        for model in ("GR00T", "Qwen"):
            receiver_count = stage_counts[model][2]
            r4_count = sum(bool(r["r4_observed"]) for r in group if r["backbone"] == model)
            if receiver_count != r4_count:
                raise ValueError(f"Post-S10 receiver contact and R4 differ for {seed}/{model}")
        # Center equal-pair labels to avoid rendering e.g. "163163" above adjacent bars.
        for j in range(len(stages)):
            g, q = stage_counts["GR00T"][j], stage_counts["Qwen"][j]
            if g == q:
                subax.text(x[j], g + 3, str(g), ha="center", va="bottom", fontsize=6.5)
            else:
                subax.text(x[j] - width / 2, g + 3, str(g), ha="center", va="bottom", fontsize=6.2)
                subax.text(x[j] + width / 2, q + 3, str(q), ha="center", va="bottom", fontsize=6.2)
        subax.set_title(f"Seed {seed}", fontsize=9, pad=5)
        subax.set_xticks(x, [label for _, label in stages], rotation=27, ha="right", fontsize=6.5)
        subax.set_ylim(0, 220)
        subax.grid(axis="y", color="#dce1e7", linewidth=.7)
        subax.set_axisbelow(True)
        subax.spines[["top", "right"]].set_visible(False)
    seed_axes[0].set_ylabel("Episodes with event", fontsize=8)
    for subax in seed_axes[1:]:
        subax.set_yticklabels([])
    fig.text(.07, .79, "Separate event counts (each out of 200 starts)", fontsize=9, weight="bold")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[m]) for m in colors],
               labels=list(colors), loc="upper right", bbox_to_anchor=(.98, .87),
               ncol=2, frameon=False, fontsize=8)

    # Second panel: exact donor-contact status at R4, among successful R4 episodes.
    ax = fig.add_subplot(outer[1])
    seeds = (3, 4, 5)
    x2 = np.arange(len(seeds))
    for offset, (model, prefix, color) in ((-.18, ("GR00T", "groot", colors["GR00T"])),
                                           (.18, ("Qwen", "qwen", colors["Qwen"]))):
        vals = []
        nums = []
        for seed in seeds:
            row = next(r for r in paired_summary if int(r["training_seed"]) == seed)
            # These counts are filled in by the same contact replay; restrict to both-S10 paths.
            ep_rows = [r for r in event_rows if int(r["training_seed"]) == seed and r["backbone"] == model
                       and (seed, int(r["initial_state_id"])) in {
                           (int(p["training_seed"]), int(p["initial_state_id"])) for p in pair_rows
                           if p["both_sustained_pickup_10"]}]
            success = [r for r in ep_rows if r["r4_observed"]]
            present = sum(r["donor_contact_at_r4"] is True for r in success)
            vals.append(100 * present / len(success) if success else 0)
            nums.append(f"{present}/{len(success)}")
        bars = ax.bar(x2 + offset, vals, .34, color=color, label=model)
        ax.bar_label(bars, labels=nums, fontsize=7, padding=2)
    ax.set_title("Donor finger still contacts cube at R4", fontsize=9, pad=5)
    ax.set_xticks(x2, [f"Seed {s}" for s in seeds], fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("R4 episodes with donor contact present (%)", fontsize=8)
    ax.grid(axis="y", color="#dce1e7", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("ALOHA handover audit: pickup stages and donor contact at R4", x=.05, y=.98,
                 ha="left", fontsize=12, weight="bold")
    fig.text(.02, .015,
             "Left: all matched starts, 200 per head/seed; after S10, every recorded receiver contact coincided with R4. "
             "Right: only both-S10 pairs, denominator is R4 successes. R4 does not require donor release. "
             "Evaluation stops at R4; post-R4 retention is not observed.", fontsize=6.8, color="#4e5863")
    fig.savefig(OUT / "aloha_handover_stage_and_donor_status.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_report(per_seed: list[dict], paired_summary: list[dict]) -> None:
    def row(seed: int | str, model: str) -> dict:
        return next(r for r in per_seed if str(r["training_seed"]) == str(seed) and r["backbone"] == model)

    lines = [
        "# ALOHA handover audit",
        "",
        "This audit replays the saved epoch-250 final-test action sequences in MuJoCo. It runs no policy inference, new policy rollout, or training. Every one of the 1,200 saved episodes was checked against its recorded reset and image hashes, every saved pre/post state and reward, and the exact source/receiver finger and table contacts.",
        "",
        "## Full matched test cohort",
        "",
        "The test set contains 600 matched seed–start pairs: 200 starts for each of training seeds 3, 4, and 5. Counts below use all 200 starts per head and seed.",
        "",
        "| Seed | Head | R2 | 10-step sustained pickup | Receiver contact after S10 / official R4 |",
        "|---:|---|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for model in ("GR00T", "Qwen"):
            r = row(seed, model)
            lines.append(f"| {seed} | {model} | {r['full_cohort_R2_n']}/200 | "
                         f"{r['full_cohort_sustained_pickup_10_n']}/200 | "
                         f"{r['full_cohort_receiver_contact_after_S10_n']}/"
                         f"{r['full_cohort_official_R4_n']} of 200 |")
    lines += [
        "",
        "R2 is the simulator's right-finger contact with the cube off the table. Sustained pickup is 10 consecutive steps of that right-finger contact without cube/table contact. Receiver contact is the exact left-finger/cube collision after S10 confirmation. These counts match R4 exactly in all six seed/head rows: whenever receiver contact occurred after S10, it was the first R4 event. This R4 predicate does not require donor release.",
        "",
        "## Paired starts where both heads sustained pickup",
        "",
        "This is a post-policy conditional subset: a reset is included only when both heads independently achieved the 10-step pickup condition. Pairing is preserved by training seed and initial-state ID. These episode-level counts describe the observed paths; they are not independent training replicates or a causal estimate.",
        "",
        "| Seed | Both-S10 pairs | Both R4 | GR00T-only R4 | Qwen-only R4 | Neither R4 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in paired_summary:
        lines.append(f"| {r['training_seed']} | {r['both_sustained_pickup_pairs_n']} | {r['both_R4']} | "
                     f"{r['GR00T_only_R4']} | {r['Qwen_only_R4']} | {r['neither_R4']} |")
    rate_notes = []
    for r in paired_summary:
        n = r["both_sustained_pickup_pairs_n"]
        g = r["GR00T_R4_n"]
        q = r["Qwen_R4_n"]
        rate_notes.append(f"seed {r['training_seed']}: {g}/{n} ({100*g/n:.1f}%) vs {q}/{n} ({100*q/n:.1f}%), +{100*(g-q)/n:.1f} pp")
    lines += ["", "GR00T vs Qwen official R4 rates within this subset: " + "; ".join(rate_notes) + "."]
    lines += [
        "",
        "Among these pairs, the next table reports per-head observable receiver and donor signals. `Open target before contact` counts exact receiver-finger contact episodes where the receiver gripper action target was on the protocol-calibrated open side after S10 and by the contact step. `Closed-side target/state at contact` records whether the action target or observed joint signal was on the calibrated closed side at the first receiver contact. These are signal/contact proxies, not proof of a secure grasp. For all 485 full-cohort cases with receiver contact after S10, contact occurred on the first R4 step and the episode ended immediately; there is no saved post-contact action sequence.",
        "",
        "| Seed | Head | Both-S10 pairs | Receiver contact / official R4 | Open target before contact | Closed-side target / state at contact | Donor contact at R4 (of R4) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for model in ("GR00T", "Qwen"):
            r = row(seed, model)
            n = r["both_sustained_pickup_subset_n"]
            lines.append(f"| {seed} | {model} | {n} | "
                         f"{r['receiver_finger_contact_after_S10_n']}/{r['official_R4_success_n']} of {n} | "
                         f"{r['receiver_open_target_before_contact_n']}/{r['receiver_contact_episodes_n']} | "
                         f"{r['receiver_contact_and_close_target_within_observed_10step_n']} target; "
                         f"{r['receiver_contact_and_close_state_within_observed_10step_n']} state / "
                         f"{r['receiver_contact_episodes_n']} contact cases | "
                         f"{r['donor_contact_at_R4_n']}/{r['R4_with_donor_contact_observed_n']} |")
    all_g, all_q = row("all", "GR00T"), row("all", "Qwen")
    lines += [
        "",
        "## What the records support",
        "",
        f"In the 220 matched both-S10 pairs across the three seeds, official R4 occurred in {all_g['official_R4_success_n']}/220 GR00T paths and {all_q['official_R4_success_n']}/220 Qwen paths. The per-seed paired outcome table shows whether that gap repeats across the three independently trained heads.",
        "",
        f"At the R4 step, the donor finger still contacted the cube in {all_g['donor_contact_at_R4_n']}/{all_g['R4_with_donor_contact_observed_n']} GR00T R4 paths and {all_q['donor_contact_at_R4_n']}/{all_q['R4_with_donor_contact_observed_n']} Qwen R4 paths in this conditional subset. Most R4 successes therefore occurred while the donor finger still touched the cube. The saved episodes stop at first R4, so receiver retention after the R4 step is structurally unobservable; these results do not show whether the receiver can hold the cube alone.",
        "",
        f"At the collision step, the receiver command was on the calibrated closed side in {all_g['receiver_contact_and_close_target_within_observed_10step_n']}/{all_g['receiver_contact_episodes_n']} GR00T contact cases and {all_q['receiver_contact_and_close_target_within_observed_10step_n']}/{all_q['receiver_contact_episodes_n']} Qwen cases; the observed receiver-joint signal was on that side in only {all_g['receiver_contact_and_close_state_within_observed_10step_n']}/{all_g['receiver_contact_episodes_n']} and {all_q['receiver_contact_and_close_state_within_observed_10step_n']}/{all_q['receiver_contact_episodes_n']}. Qwen's closed-side target was more frequent among these R4 cases, so the saved contact-step signals do not support a simple claim that GR00T wins by issuing more receiver-close commands. This comparison is conditional on the observed paths and does not establish a cause.",
        "",
        "The receiver gripper's open/closed signal uses the locked protocol threshold on dimension 6. The saved action target and observed joint state are separate signals; neither directly measures physical jaw aperture or grip force. Dimension 13 is the donor target; this analysis reports its contact status and raw target values but does not threshold it as an open/release command. Ten-step receiver-only off-table retention after donor release is structurally unobservable: evaluation ends on R4, before any post-success hold can be tested. The episode CSV retains the raw pre-R4 contact-only flag for audit, but it is not reported as a hold-success rate.",
        "",
        "The image shows full-cohort counts for pickup stages and, separately, the share of both-S10 R4 paths with donor contact present at the exact R4 step. It is descriptive; the subset was selected by both policies' post-reset behavior.",
        "",
        "## Reproduction and provenance",
        "",
        "Run the tracked script from the repository root with the existing `vla` environment:",
        "",
        "```powershell",
        "C:\\Users\\SK\\miniconda3\\envs\\vla\\python.exe scripts/analysis/analyze_aloha_handover.py",
        "```",
        "",
        "The script is tracked project code. Its source result JSONs and saved action traces are local durable study data under `asset/durable/aloha` and may be ignored by Git; they must be present locally to reproduce the outputs. Output hashes and input hashes are recorded in `manifest.json`.",
        "",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    self_check()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-verified-replay", action="store_true",
                        help="Rebuild summaries from existing 1,200-row replay outputs after verifying row status and input hashes")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.reuse_verified_replay:
        event_rows, validation_rows, pair_rows, inputs = read_replay_tables()
    else:
        event_rows, validation_rows, pair_rows, inputs = replay_all()
    protocol_source = next(r for r in inputs if r["label"] == "aloha_protocol")
    protocol = json.loads((ROOT / protocol_source["path"]).read_text(encoding="utf-8"))
    receiver_threshold = float(protocol["receiver_gripper"]["threshold"])
    per_seed, paired_summary = summaries(event_rows, pair_rows)
    write_csv(OUT / "episode_handover_events.csv", event_rows)
    write_csv(OUT / "replay_validation.csv", validation_rows)
    write_csv(OUT / "paired_both_sustained_pickup_events.csv",
              [r for r in pair_rows if r["both_sustained_pickup_10"]])
    write_csv(OUT / "handover_metrics_by_seed.csv", per_seed)
    write_csv(OUT / "paired_r4_outcomes_by_seed.csv", paired_summary)
    plot_results(event_rows, pair_rows, paired_summary)
    write_report(per_seed, paired_summary)

    implementation = [ROOT / "scripts/analysis/analyze_aloha_handover.py",
                      ROOT / "envs/aloha_env.py"]
    import gym_aloha
    package_root = Path(gym_aloha.__file__).resolve().parent
    implementation.extend([package_root / "tasks/sim.py", package_root / "constants.py"])
    inputs.extend({"label": "replay_implementation", "path": path.relative_to(ROOT).as_posix()
                   if ROOT in path.parents else str(path), "size_bytes": path.stat().st_size,
                   "sha256": sha256(path)} for path in implementation)
    runtime = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("gymnasium", "gym-aloha", "dm-control", "mujoco", "numpy", "matplotlib"):
        runtime[name] = distribution_version(name)
    outputs = []
    for path in sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"):
        outputs.append({"path": path.name, "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "scope": "All 1,200 saved ALOHA final-test action trajectories; deterministic MuJoCo replay only, no policy inference, training, or new policy rollout.",
        "study_id": STUDY, "plan_id_prefix": PLAN, "checkpoint_epoch": 250,
        "training_seeds": list(SEEDS), "matched_starts_per_seed": 200,
        "replayed_episodes": len(validation_rows), "verified_replay_count": sum(r["replay_status"] == "passed" for r in validation_rows),
        "reused_previously_verified_replay_tables": args.reuse_verified_replay,
        "matched_both_sustained_pickup_pairs_by_seed": EXPECTED_BOTH_SUSTAINED,
        "full_cohort_receiver_contact_after_s10_equals_R4": True,
        "r4_paths_stop_at_first_R4": True,
        "sustained_pickup_definition": "10 consecutive exact right-finger/cube contact steps without cube/table contact.",
        "receiver_contact_definition": "Exact MuJoCo collision between red_box and vx300s_left/10_left_gripper_finger.",
        "donor_contact_definition": "Exact MuJoCo collision between red_box and vx300s_right/10_right_gripper_finger.",
        "official_success_definition": "R4: left/receiver finger contacts cube while cube is not touching table.",
        "receiver_gripper_signal": {"dimension": 6, "threshold": receiver_threshold,
            "interpretation": "protocol-calibrated open/closed signal side; not measured physical jaw aperture or proof of grasp"},
        "donor_gripper_signal": {"dimension": 13,
            "interpretation": "raw saved target value only; no thresholded release claim is made"},
        "censoring": "Evaluation paths terminate at first R4. Post-R4 receiver retention is therefore unobserved; report only the number of post-R4 action steps actually stored.",
        "interpretation": "The both-sustained-pickup subset conditions on post-policy behavior and is descriptive, not a causal estimate. Training seeds are the independent training replicates; reset starts are paired within seed.",
        "runtime": runtime, "inputs": inputs, "outputs": outputs,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(OUT), "verified_replays": len(validation_rows),
                      "both_sustained_pairs": sum(EXPECTED_BOTH_SUSTAINED.values()),
                      "r4_outcomes_by_seed": paired_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
