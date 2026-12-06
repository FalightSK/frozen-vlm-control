"""Extend every timeout in the matched epoch-250 ALOHA final test to action 560."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scripts.analysis import run_aloha_equal_pickup_time as base

CAPS = (400, 450, 500, 560)
OUT = ROOT / "asset/durable/aloha/full_horizon_560/aloha_progression_250_v1"
REPORT = ROOT / "docs/analysis/aloha_full_horizon_560"


def make_lock():
    groups = {}
    expected = {"GR00T": (99, 85, 129), "Qwen": (69, 36, 67)}
    path = ROOT / "docs/analysis/aloha_full_cohort/episode_stage_classification.csv"
    events = {}
    for row in base.read_csv(path):
        key = int(row["training_seed"]), row["backbone"], int(row["initial_state_id"])
        if key in events or row["replay_status"] != "passed":
            raise ValueError(f"Duplicate or unverified archive: {key}")
        events[key] = row
    if len(events) != 1200:
        raise ValueError("Expected 1,200 archived paths")
    for seed in base.SEEDS:
        for model, exp in base.MODELS:
            record, checkpoint, trace = base.record_and_trace(seed, exp)
            episodes = record["episodes"]
            if {int(ep["initial_state_id"]) for ep in episodes} != set(range(10000, 10200)):
                raise ValueError("Final cohort has unexpected reset IDs")
            rows = []
            for index, episode in enumerate(episodes):
                start = int(episode["initial_state_id"])
                event = events[seed, model, start]
                first_r4 = int(event["first_r4_step"]) if event["first_r4_step"] else None
                if (bool(first_r4) != episode["is_success"] or
                        int(episode["steps"]) != (first_r4 or 400) or
                        episode["initial_state_sha256"] != event["reset_state_sha256"]):
                    raise ValueError(f"Archive mismatch {seed}/{model}/{start}")
                rows.append(dict(episode, index=index, r4=first_r4,
                                 s10=int(event["s10_confirmation_step"]) if event["s10_confirmation_step"] else None))
            if sum(bool(row["r4"]) for row in rows) != expected[model][seed - 3]:
                raise ValueError(f"Unexpected archived success count {seed}/{model}")
            groups[f"{seed}/{model}"] = {
                "seed": seed, "model": model, "exp": exp, "episodes": rows,
                "checkpoint_sha256": base.sha256(checkpoint), "trace_sha256": base.sha256(trace),
            }
    for seed in base.SEEDS:
        heads = [{r["initial_state_id"]: r for r in groups[f"{seed}/{m}"]["episodes"]} for m, _ in base.MODELS]
        for key, left in heads[0].items():
            if any(left[field] != heads[1][key][field] for field in
                   ("initial_state_sha256", "initial_observation_sha256", "environment_seed")):
                raise ValueError(f"Unmatched archived start {seed}/{key}")
    lock = {"caps": CAPS, "stage_source_sha256": base.sha256(path), "groups": groups,
            "script_sha256": base.sha256(Path(__file__)),
            "replay_loader_sha256": base.sha256(Path(base.__file__))}
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUT / "cohort_lock.json"
    if lock_path.exists():
        previous = json.loads(lock_path.read_text(encoding="utf-8"))
        if previous != json.loads(json.dumps(lock)):
            raise ValueError("Frozen cohort or runner differs")
    else:
        base.atomic_json(lock_path, lock)
    return lock, base.sha256(lock_path)


def continue_timeout(env, arm, group, row, trace, signature):
    from data.aloha import resize_frame
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
    from experiment_protocol import seed_everything

    index = row["index"]
    prefix = f"ep{index:04d}_"
    if int(trace["initial_state_ids"][index]) != row["initial_state_id"]:
        raise ValueError("Archived trace order differs")
    actions, states, next_states, rewards = (trace[prefix + k] for k in ("action", "state", "next_state", "reward"))
    if any(len(a) != 400 for a in (actions, states, next_states, rewards)):
        raise ValueError("Expected exactly 400 archived transitions")
    obs, _ = env.reset(seed=int(row["environment_seed"]))
    physics = env.unwrapped._env.physics
    if (_mujoco_state_sha256(physics.data) != row["initial_state_sha256"] or
            _observation_image_sha256(obs["pixels"]["top"]) != row["initial_observation_sha256"]):
        raise ValueError("Reset parity failed")
    seed_everything(int(row["policy_sampling_seed"]))
    arm.agent.reset()
    first_contact = first_s10 = r4 = None
    consecutive = 0
    max_delta = 0.0
    for step in range(1, CAPS[-1] + 1):
        state = np.asarray(obs["agent_pos"], np.float32)
        image = resize_frame(obs["pixels"]["top"], arm.cfg.aloha_img_w, arm.cfg.aloha_img_h)
        action = arm.agent.act(image, state).astype(np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        if step <= 400:
            delta = max(float(np.max(np.abs(state - states[step - 1]))),
                        float(np.max(np.abs(action - actions[step - 1]))),
                        float(np.max(np.abs(np.asarray(obs["agent_pos"]) - next_states[step - 1]))))
            max_delta = max(max_delta, delta)
            if delta > 1e-6 or int(reward) != int(rewards[step - 1]):
                raise ValueError(f"Archive action/state/reward mismatch at action {step}")
        donor, _, table = base.contact_state(physics)
        if donor and first_contact is None:
            first_contact = step
        consecutive = consecutive + 1 if donor and not table else 0
        if consecutive == 10 and first_s10 is None:
            first_s10 = step
        if step == 400 and first_s10 != row["s10"]:
            raise ValueError("Archived S10 mismatch")
        if int(reward) == 4:
            if step <= 400:
                raise ValueError("Unexpected success in archived timeout prefix")
            r4 = step
            break
        if terminated or (truncated and step != CAPS[-1]):
            raise ValueError(f"Episode ended without R4 before target horizon at action {step}")
    return {"status": "complete", "lock_sha256": signature, "seed": group["seed"], "model": group["model"],
            "start": row["initial_state_id"], "r4": r4, "s10": first_s10, "contact": first_contact,
            "steps": step, "verified_prefix_actions": 400, "max_abs_prefix_difference": max_delta}


def run(lock, signature, smoke):
    import os
    import torch
    from scripts.evaluate import deterministic_inference

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    deterministic_inference()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the locked continuation")
    runtime = base.runtime_details()
    if (runtime["torch"], runtime["transformers"], runtime["huggingface_hub"]) != ("2.10.0", "4.57.6", "0.36.0"):
        raise RuntimeError(f"Wrong continuation runtime: {runtime}")
    runtime_path = OUT / "runtime.json"
    if runtime_path.exists() and json.loads(runtime_path.read_text(encoding="utf-8")) != runtime:
        raise ValueError("Runtime differs from the saved campaign")
    base.atomic_json(runtime_path, runtime)
    records = OUT / "records"
    records.mkdir(exist_ok=True)
    env = base.prepare_env()
    try:
        for group in lock["groups"].values():
            pending = []
            for row in group["episodes"]:
                if row["r4"] or (smoke and (group["seed"] != 3 or row["initial_state_id"] != 10008)):
                    continue
                path = records / f"s{group['seed']}_{group['model']}_{row['initial_state_id']}.json"
                if path.exists():
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    if saved.get("lock_sha256") != signature or saved.get("status") != "complete":
                        raise ValueError(f"Invalid continuation record: {path}")
                else:
                    pending.append((row, path))
            if not pending:
                continue
            arm = base.LoadedArm(group["seed"], group["model"], group["exp"], torch.device("cuda"))
            with np.load(arm.trace_path, allow_pickle=False) as trace:
                for row, path in pending:
                    result = continue_timeout(env, arm, group, row, trace, signature)
                    base.atomic_json(path, result)
                    print(path.stem, "S10", result["s10"], "R4", result["r4"], "steps", result["steps"], flush=True)
            del arm
            torch.cuda.empty_cache()
    finally:
        env.close()


def summarize(lock, signature):
    counts, rows = [], []
    for group in lock["groups"].values():
        observed = []
        for episode in group["episodes"]:
            start = episode["initial_state_id"]
            path = OUT / "records" / f"s{group['seed']}_{group['model']}_{start}.json"
            if episode["r4"]:
                result = {"r4": episode["r4"], "s10": episode["s10"], "steps": episode["steps"]}
            elif path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
                if (result.get("lock_sha256") != signature or result.get("verified_prefix_actions") != 400 or
                        result.get("status") != "complete" or
                        (result["r4"] is None and result["steps"] != CAPS[-1])):
                    raise ValueError(f"Invalid continuation record: {path}")
            else:
                result = None
            observed.append((episode, result))
            rows.append({"seed": group["seed"], "model": group["model"], "start": start,
                         "s10_by_400": episode["s10"], "r4_by_400": episode["r4"],
                         "observed_extended": result is not None,
                         "s10_extended": result["s10"] if result else None,
                         "r4_extended": result["r4"] if result else None})
        for cap in CAPS:
            missing = sum(r is None for _, r in observed) if cap > 400 else 0
            successes = sum(e["r4"] is not None for e, _ in observed) if cap == 400 else sum(
                r is not None and r["r4"] is not None and r["r4"] <= cap for _, r in observed)
            counts.append({"seed": group["seed"], "model": group["model"], "cap": cap, "expected": 200,
                           "successes_observed": successes, "unverified": missing,
                           "success_rate": successes / 200 if not missing else None,
                           "new_r4_with_s10_by_400": sum(e["r4"] is None and e["s10"] is not None and
                               r is not None and r["r4"] is not None and r["r4"] <= cap for e, r in observed),
                           "new_r4_without_s10_by_400": sum(e["r4"] is None and e["s10"] is None and
                               r is not None and r["r4"] is not None and r["r4"] <= cap for e, r in observed)})
    REPORT.mkdir(parents=True, exist_ok=True)
    base.write_csv(REPORT / "by_seed_and_deadline.csv", counts)
    base.write_csv(REPORT / "paired_paths.csv", rows)
    unresolved = sum(not row["observed_extended"] for row in rows)
    print(f"{1200 - unresolved}/1200 extended outcomes verified; {unresolved} pending", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("lock", "smoke", "all", "summarize"), required=True)
    args = parser.parse_args()
    lock, signature = make_lock()
    if args.mode in ("smoke", "all"):
        run(lock, signature, args.mode == "smoke")
    summarize(lock, signature)


if __name__ == "__main__":
    main()
