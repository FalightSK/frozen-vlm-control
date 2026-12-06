"""Replay locked ALOHA candidate prefixes and save exact pre-contact observations."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "analysis" / "aloha_full_cohort"
STUDY = "aloha_progression_250_v1"
MODELS = {"GR00T": "exp05", "Qwen": "exp06"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contacts_for(physics, mujoco) -> tuple[bool, bool, bool]:
    pairs = set()
    for contact in physics.data.contact[:physics.data.ncon]:
        a = physics.model.id2name(int(contact.geom1), "geom")
        b = physics.model.id2name(int(contact.geom2), "geom")
        pairs.add((a, b))
        pairs.add((b, a))
    cube = "red_box"
    donor = (cube, "vx300s_right/10_right_gripper_finger") in pairs
    receiver = (cube, "vx300s_left/10_left_gripper_finger") in pairs
    table = (cube, "table") in pairs
    return bool(donor), bool(receiver), bool(table)


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(ROOT))
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import mujoco
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
    from scripts.analysis.run_aloha_equal_pickup_time import record_and_trace

    selection_path = OUT / "next_probe_selection.csv"
    with selection_path.open(newline="", encoding="utf-8") as stream:
        selected = list(csv.DictReader(stream))
    if len(selected) != 6:
        raise ValueError(f"Expected six frozen seed/direction candidates; found {len(selected)}")

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    physics, task = env.unwrapped._env.physics, env.unwrapped._env.task
    original_get_observation = task.get_observation
    original_format = env.unwrapped._format_raw_obs
    path_rows, snapshots = [], {}
    input_hashes = {selection_path.relative_to(ROOT).as_posix(): sha256(selection_path)}
    try:
        for pair in selected:
            seed = int(pair["training_seed"])
            start = int(pair["initial_state_id"])
            query_step = int(pair["query_action_step_before_first_paired_reward_1_or_2"])
            for model, exp in MODELS.items():
                prefix_name = {"GR00T": "groot", "Qwen": "qwen"}[model]
                record, checkpoint_path, trace_path = record_and_trace(seed, exp)
                episodes = record["episodes"]
                episode_index = next(i for i, ep in enumerate(episodes)
                                     if int(ep["initial_state_id"]) == start)
                episode = episodes[episode_index]
                input_hashes[checkpoint_path.relative_to(ROOT).as_posix()] = sha256(checkpoint_path)
                input_hashes[trace_path.relative_to(ROOT).as_posix()] = sha256(trace_path)
                result_path = (ROOT / "asset" / "durable" / "aloha" / "evaluation_results"
                               / STUDY / "415a08a2c6f2" / "aloha" / exp
                               / f"seed_{seed:03d}" / "final_test.json")
                input_hashes[result_path.relative_to(ROOT).as_posix()] = sha256(result_path)

                with np.load(trace_path, allow_pickle=False) as archive:
                    if int(archive["initial_state_ids"][episode_index]) != start:
                        raise ValueError(f"Trace/result ID mismatch: {seed}/{start}/{model}")
                    prefix = f"ep{episode_index:04d}_"
                    actions = np.asarray(archive[prefix + "action"], dtype=np.float32)
                    states = np.asarray(archive[prefix + "state"], dtype=np.float32)
                    next_states = np.asarray(archive[prefix + "next_state"], dtype=np.float32)
                    rewards = np.asarray(archive[prefix + "reward"], dtype=np.int16)
                    first_r1_or_r2 = np.flatnonzero(np.isin(rewards, (1, 2)))
                    reward_step = int(first_r1_or_r2[0]) + 1 if len(first_r1_or_r2) else None
                    stated_step = pair[f"{prefix_name}_first_reward_1_or_2_step"]
                    if (reward_step is None) != (stated_step == "") or (
                            reward_step is not None and reward_step != int(stated_step)):
                        raise ValueError(f"Frozen reward-bound mismatch: {seed}/{start}/{model}")
                    if not 1 <= query_step <= len(actions):
                        raise ValueError(f"Query action outside archived episode: {seed}/{start}/{model}")

                    task.get_observation = original_get_observation
                    env.unwrapped._format_raw_obs = original_format
                    obs, _ = env.reset(seed=int(episode["environment_seed"]))
                    reset_hash_ok = (
                        _mujoco_state_sha256(physics.data) == episode["initial_state_sha256"]
                        and _observation_image_sha256(obs["pixels"]["top"])
                        == episode["initial_observation_sha256"]
                    )
                    if not reset_hash_ok or not np.allclose(
                            obs["agent_pos"], states[0], atol=1e-6, rtol=0):
                        raise ValueError(f"Locked reset parity failed: {seed}/{start}/{model}")

                    def state_only_observation(self, sim_physics):
                        return {"qpos": self.get_qpos(sim_physics)}

                    def state_only_format(self, raw):
                        return {"agent_pos": raw["qpos"]}

                    task.get_observation = state_only_observation.__get__(task)
                    env.unwrapped._format_raw_obs = state_only_format.__get__(env.unwrapped)
                    first_donor_step = 0 if contacts_for(physics, mujoco)[0] else None
                    first_receiver_step = 0 if contacts_for(physics, mujoco)[1] else None
                    donor, receiver, table = contacts_for(physics, mujoco)
                    for step in range(1, query_step):
                        if not np.allclose(obs["agent_pos"], states[step - 1], atol=1e-6, rtol=0):
                            raise ValueError(f"Saved pre-state mismatch: {seed}/{start}/{model}/{step}")
                        obs, reward, _, _, _ = env.step(actions[step - 1])
                        if (int(reward) != int(rewards[step - 1])
                                or not np.allclose(obs["agent_pos"], next_states[step - 1],
                                                   atol=1e-6, rtol=0)):
                            raise ValueError(f"Saved action replay mismatch: {seed}/{start}/{model}/{step}")
                        donor, receiver, table = contacts_for(physics, mujoco)
                        expected_reward = (4 if receiver and not table else 3 if receiver else
                                           2 if donor and not table else 1 if donor else 0)
                        if int(reward) != expected_reward:
                            raise ValueError(f"Contact/reward parity mismatch: {seed}/{start}/{model}/{step}")
                        if donor and first_donor_step is None:
                            first_donor_step = step
                        if receiver and first_receiver_step is None:
                            first_receiver_step = step

                    if not np.allclose(obs["agent_pos"], states[query_step - 1], atol=1e-6, rtol=0):
                        raise ValueError(f"Query state does not match saved state: {seed}/{start}/{model}")
                    prefix_donor = first_donor_step is not None and first_donor_step < query_step
                    prefix_receiver = first_receiver_step is not None and first_receiver_step < query_step
                    contact_free = not prefix_donor and not prefix_receiver and not donor and not receiver

                    # Reconstruct the exact policy observation at the query state. No action is stepped.
                    task.get_observation = original_get_observation
                    env.unwrapped._format_raw_obs = original_format
                    raw = task.get_observation(physics)
                    query_obs = env.unwrapped._format_raw_obs(raw)
                    if not np.allclose(query_obs["agent_pos"], states[query_step - 1],
                                        atol=1e-6, rtol=0):
                        raise ValueError(f"Rendered query state differs from archive: {seed}/{start}/{model}")
                    image = np.asarray(query_obs["pixels"]["top"]).copy()
                    query_state = np.asarray(query_obs["agent_pos"], dtype=np.float32).copy()
                    query_qpos = np.asarray(physics.data.qpos, dtype=np.float64).copy()
                    image_hash = _observation_image_sha256(image)
                    snapshots[f"s{seed}_start{start}_{model}_image"] = image
                    snapshots[f"s{seed}_start{start}_{model}_state"] = query_state
                    snapshots[f"s{seed}_start{start}_{model}_sim_qpos"] = query_qpos
                    path_rows.append({
                        "training_seed": seed, "initial_state_id": start, "backbone": model,
                        "query_action_step_1based": query_step,
                        "source_reward_first_r1_or_r2_step": reward_step or "",
                        "source_first_donor_contact_action_step": first_donor_step or "",
                        "source_first_receiver_contact_action_step": first_receiver_step or "",
                        "donor_contact_at_query_observation": donor,
                        "receiver_contact_at_query_observation": receiver,
                        "cube_table_contact_at_query_observation": table,
                        "donor_contact_before_query": prefix_donor,
                        "receiver_contact_before_query": prefix_receiver,
                        "strict_precontact_query": contact_free,
                        "reset_and_initial_image_hashes_match": reset_hash_ok,
                        "saved_state_reward_contact_prefix_parity": True,
                        "query_state_hash": _mujoco_state_sha256(physics.data),
                        "query_state_max_abs_diff_from_archived": float(np.max(
                            np.abs(query_state - states[query_step - 1]))),
                        "query_top_image_sha256": image_hash,
                    })
                    task.get_observation = original_get_observation
                    env.unwrapped._format_raw_obs = original_format
    finally:
        task.get_observation = original_get_observation
        env.unwrapped._format_raw_obs = original_format
        env.close()

    OUT.mkdir(parents=True, exist_ok=True)
    table_path = OUT / "probe_contact_verification.csv"
    with table_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(path_rows[0]))
        writer.writeheader()
        writer.writerows(path_rows)
    snapshot_path = OUT / "probe_query_observations.npz"
    np.savez_compressed(snapshot_path, **snapshots)
    source_paths = [
        Path(__file__).resolve(),
        ROOT / "scripts" / "analysis" / "run_aloha_equal_pickup_time.py",
        ROOT / "scripts" / "analysis" / "analyze_aloha_handover.py",
        ROOT / "envs" / "aloha_env.py",
        Path(gym_aloha.__file__).resolve().parent / "env.py",
        Path(gym_aloha.__file__).resolve().parent / "tasks" / "sim.py",
        Path(gym_aloha.__file__).resolve().parent / "constants.py",
    ]
    source_paths.extend(path for path in
                        (Path(gym_aloha.__file__).resolve().parent / "assets").rglob("*")
                        if path.is_file())
    for path in source_paths:
        input_hashes[path.relative_to(ROOT).as_posix() if ROOT in path.parents else str(path)] = sha256(path)
    try:
        gym_aloha_version = importlib.metadata.version("gym-aloha")
    except importlib.metadata.PackageNotFoundError:
        gym_aloha_version = "version metadata unavailable"
    manifest = {
        "scope": "Replay saved actions only up to six frozen native query boundaries; no policy inference, new rollout, training, or GPU.",
        "candidate_count": len(selected), "path_count": len(path_rows),
        "strict_precontact_paths": sum(row["strict_precontact_query"] for row in path_rows),
        "strict_precontact_candidates": sum(
            all(row["strict_precontact_query"] for row in path_rows
                if int(row["training_seed"]) == int(pair["training_seed"])
                and int(row["initial_state_id"]) == int(pair["initial_state_id"]))
            for pair in selected),
        "input_hashes_sha256": input_hashes,
        "script_sha256": sha256(Path(__file__).resolve()),
        "outputs_sha256": {table_path.name: sha256(table_path), snapshot_path.name: sha256(snapshot_path)},
        "gpu_used": False,
        "runtime": {"python": sys.version.split()[0], "gymnasium": gym.__version__,
                    "mujoco": mujoco.__version__, "gym_aloha": gym_aloha_version},
    }
    manifest_path = OUT / "probe_contact_verification_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(path_rows)} source paths; strict pre-contact candidates="
          f"{manifest['strict_precontact_candidates']}/6")


if __name__ == "__main__":
    main()
