"""Equalize ALOHA action budget after verified 10-step sustained pickup.

The script replays each original policy continuously from its saved reset using
the locked epoch-250 checkpoint and recorded policy seed. It verifies the full
archived action/state/reward prefix before accepting any post-S10 extension.
No training, policy changes, or post-R4 grip claims are made.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
STUDY = "aloha_progression_250_v1"
PLAN = "415a08a2c6f2"
SEEDS = (3, 4, 5)
MODELS = (("GR00T", "exp05"), ("Qwen", "exp06"))
WINDOW_ACTIONS = 160
DT_SEC = 0.02
ORIGINAL_LIMIT = 400
MAX_S10_STEP = 400
ENV_LIMIT = MAX_S10_STEP + WINDOW_ACTIONS
OUT = ROOT / "docs" / "analysis" / "aloha_equal_pickup_time"
DATA = ROOT / "asset" / "durable" / "aloha" / "equal_pickup_time" / STUDY / PLAN
PAIR_CSV = ROOT / "docs" / "analysis" / "aloha_handover" / "paired_both_sustained_pickup_events.csv"
EVENT_CSV = ROOT / "docs" / "analysis" / "aloha_handover" / "episode_handover_events.csv"
EXPECTED_PAIRS_BY_SEED = {3: 69, 4: 59, 5: 92}
EXPECTED_BASELINE_R4 = {"GR00T": 180, "Qwen": 142}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_details() -> dict:
    import torch
    import transformers
    import mujoco
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": importlib.metadata.version("huggingface-hub"),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
        "mujoco": mujoco.__version__,
        "transformers_source_root": os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT", "native environment"),
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact_state(physics) -> tuple[bool, bool, bool]:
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


def equal_window_outcome(r4_elapsed: int | None, observed: int, target: int) -> str:
    """A successful event is observed; a non-event needs the complete window."""
    if r4_elapsed is not None and 0 <= r4_elapsed <= target:
        return "R4_within_window"
    if observed >= target:
        return "no_R4_full_window"
    return "censored_before_window_end"


def pair_outcome(groot: str, qwen: str) -> str:
    allowed = {"R4_within_window", "no_R4_full_window"}
    if groot not in allowed or qwen not in allowed:
        if "censored_before_window_end" in (groot, qwen):
            return "Censored pair"
        return "Unverified pair"
    g = groot == "R4_within_window"
    q = qwen == "R4_within_window"
    if g and q:
        return "Both R4"
    if g:
        return "GR00T only"
    if q:
        return "Qwen only"
    if groot == "censored_before_window_end" or qwen == "censored_before_window_end":
        return "Censored pair"
    return "Neither R4"


def r4_in_saved_prefix(first_r4_step: int | None, saved_steps: int) -> int | None:
    """Ignore an R4 reached only in an extension when checking baseline parity."""
    return first_r4_step if first_r4_step is not None and first_r4_step <= saved_steps else None


def self_check() -> None:
    assert equal_window_outcome(160, 14, 160) == "R4_within_window"
    assert equal_window_outcome(161, 160, 160) == "no_R4_full_window"
    assert equal_window_outcome(None, 159, 160) == "censored_before_window_end"
    assert equal_window_outcome(None, 160, 160) == "no_R4_full_window"
    assert r4_in_saved_prefix(380, 400) == 380
    assert r4_in_saved_prefix(457, 400) is None
    assert r4_in_saved_prefix(None, 400) is None
    assert pair_outcome("R4_within_window", "no_R4_full_window") == "GR00T only"
    assert pair_outcome("censored_before_window_end", "no_R4_full_window") == "Censored pair"


def load_cohort() -> tuple[list[dict], dict]:
    from scripts.analysis.analyze_aloha_handover import (
        read_replay_tables,
    )

    pairs_csv = read_csv(PAIR_CSV)
    events, validations, _, _ = read_replay_tables()
    event_index = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                   for r in events}
    validation_index = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                        for r in validations}
    if len(pairs_csv) != sum(EXPECTED_PAIRS_BY_SEED.values()):
        raise ValueError(f"Expected 220 locked both-S10 pairs, found {len(pairs_csv)}")
    pairs = []
    for row in pairs_csv:
        seed, start = int(row["training_seed"]), int(row["initial_state_id"])
        if seed not in SEEDS or row["both_sustained_pickup_10"].lower() != "true":
            raise ValueError(f"Unexpected/non-S10 cohort row: {row}")
        by_model = {}
        for model, _ in MODELS:
            key = (seed, start, model)
            event = event_index.get(key)
            validation = validation_index.get(key)
            if not event or not validation or validation["replay_status"] != "passed":
                raise ValueError(f"No verified saved path: {key}")
            if not event["sustained_pickup_10_confirmation_step"]:
                raise ValueError(f"Missing S10 confirmation: {key}")
            by_model[model] = event
        pairs.append({"training_seed": seed, "initial_state_id": start, "events": by_model})
    seed_counts = Counter(p["training_seed"] for p in pairs)
    if dict(seed_counts) != EXPECTED_PAIRS_BY_SEED:
        raise ValueError(f"Unexpected seed counts: {dict(seed_counts)}")
    for model, expected in EXPECTED_BASELINE_R4.items():
        observed = sum(bool(p["events"][model]["r4_observed"]) for p in pairs)
        if observed != expected:
            raise ValueError(f"Archived baseline {model} R4 count is {observed}, expected {expected}")
    if len({(p["training_seed"], p["initial_state_id"]) for p in pairs}) != len(pairs):
        raise ValueError("Duplicate matched reset in locked cohort")
    return sorted(pairs, key=lambda p: (p["training_seed"], p["initial_state_id"])), event_index


def record_and_trace(seed: int, exp: str) -> tuple[dict, Path, Path]:
    base = ROOT / "asset" / "durable" / "aloha"
    results = base / "evaluation_results" / STUDY / PLAN / "aloha" / exp / f"seed_{seed:03d}" / "final_test.json"
    record = json.loads(results.read_text(encoding="utf-8"))
    if record.get("training_seed") != seed or record.get("checkpoint_epoch") != 250:
        raise ValueError(f"Expected epoch-250 final-test record: {results}")
    checkpoint = (base / "evaluation_checkpoints" / STUDY / PLAN / "aloha" / exp
                  / f"seed_{seed:03d}" / "final_test.pt")
    expected_checkpoint = record.get("selected_checkpoint_sha256")
    if (not checkpoint.is_file() or sha256(checkpoint) != expected_checkpoint
            or record.get("checkpoint_sha256") != expected_checkpoint):
        raise ValueError(f"Locked checkpoint hash mismatch/missing: {checkpoint}")
    trace = base / record["trajectory"]["path"]
    if (not trace.is_file() or trace.stat().st_size != record["trajectory"]["size_bytes"]
            or sha256(trace) != record["trajectory"]["sha256"]):
        raise ValueError(f"Final-test trajectory integrity mismatch: {trace}")
    return record, checkpoint, trace


def locked_cohort_artifacts(pairs: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair in pairs:
        row = {"training_seed": pair["training_seed"], "initial_state_id": pair["initial_state_id"]}
        for model, _ in MODELS:
            e = pair["events"][model]
            row[f"{model.lower()}_s10_confirmation_step"] = int(e["sustained_pickup_10_confirmation_step"])
            row[f"{model.lower()}_baseline_r4_step"] = e["first_r4_step"]
            row[f"{model.lower()}_baseline_r4"] = str(e["r4_observed"]).lower()
        rows.append(row)
    write_csv(OUT / "locked_cohort.csv", rows)
    overlay_script = ROOT / "scripts" / "analysis" / "run_aloha_equal_pickup_time_overlay.py"
    input_files = [PAIR_CSV, EVENT_CSV, Path(__file__).resolve(), overlay_script,
                   ROOT / "experiment_protocol.py", ROOT / "models" / "vla.py",
                   ROOT / "models" / "backbones.py", ROOT / "models" / "vision_patch_projection.py",
                   ROOT / "models" / "vla_train.py", ROOT / "models" / "flow_matching.py",
                   ROOT / "envs" / "aloha_env.py",
                   ROOT / "docs" / "analysis" / "aloha_handover" / "replay_validation.csv"]
    checkpoints, trajectories = {}, {}
    for seed in SEEDS:
        for model, exp in MODELS:
            rec, ckpt, trace = record_and_trace(seed, exp)
            checkpoints[f"{model}_seed_{seed}"] = {
                "path": ckpt.relative_to(ROOT).as_posix(),
                "sha256": rec["selected_checkpoint_sha256"],
                "epoch": rec["checkpoint_epoch"],
                "training_seed": rec["training_seed"],
            }
            trajectories[f"{model}_seed_{seed}"] = {
                "result": rec["trajectory"]["path"],
                "result_sha256": sha256((ROOT / "asset" / "durable" / "aloha" / rec["trajectory"]["path"]).resolve())
                    if not Path(rec["trajectory"]["path"]).is_absolute() else sha256(Path(rec["trajectory"]["path"])),
                "size_bytes": rec["trajectory"]["size_bytes"],
            }
            input_files.extend((ckpt, trace,
                                ROOT / "asset" / "durable" / "aloha" / "evaluation_results" / STUDY
                                / PLAN / "aloha" / exp / f"seed_{seed:03d}" / "final_test.json"))
    try:
        import gym_aloha
        sim_root = Path(gym_aloha.__file__).resolve().parent
        input_files.extend(p for p in sim_root.rglob("*") if p.is_file()
                           and p.suffix.lower() in {".py", ".xml", ".mjcf", ".obj", ".stl", ".png"})
        import dm_control
        dm_root = Path(dm_control.__file__).resolve().parent
        input_files.extend(p for p in dm_root.rglob("*") if p.is_file()
                           and p.suffix.lower() in {".py", ".xml", ".mjcf"})
    except ImportError as exc:
        raise RuntimeError("Gym-Aloha and dm_control must be available in the selected existing environment") from exc
    overlay_root = os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT")
    if overlay_root:
        for package_name in ("transformers", "huggingface_hub"):
            package_root = Path(overlay_root) / package_name
            if not package_root.is_dir():
                raise FileNotFoundError(f"Overlay package source missing: {package_root}")
            input_files.extend(p for p in package_root.rglob("*") if p.is_file()
                               and p.suffix.lower() in {".py", ".json", ".txt"})
    input_hashes = {}
    for path in sorted(set(p.resolve() for p in input_files)):
        try:
            label = path.relative_to(ROOT).as_posix()
        except ValueError:
            label = f"external:{path}"
        input_hashes[label] = sha256(path)
    lock = {
        "study_id": STUDY, "plan_id": PLAN, "pair_count": len(pairs),
        "pairs_by_training_seed": EXPECTED_PAIRS_BY_SEED,
        "window_actions_after_s10_confirmation": WINDOW_ACTIONS,
        "action_interval_seconds": DT_SEC,
        "equalized_window_seconds": round(WINDOW_ACTIONS * DT_SEC, 4),
        "cohort_condition": "both policy paths have the previously verified 10-consecutive-step donor-finger/cube contact with no cube/table contact",
        "checkpoints": checkpoints,
        "trajectories": trajectories,
        "inputs": input_hashes,
        "original_action_limit": ORIGINAL_LIMIT,
        "max_replay_episode_steps": ENV_LIMIT,
        "transformers_overlay_source_root": overlay_root or "none",
        "classification": "R4 by action S10+160 (inclusive) counts as equal-window success; a no-R4 path requires all 160 post-S10 actions observed; earlier non-R4 truncation is censored.",
        "runner_sha256": sha256(Path(__file__).resolve()),
    }
    lock["lock_sha256"] = hashlib.sha256(
        json.dumps(lock, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (OUT / "cohort_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


class LoadedArm:
    def __init__(self, seed: int, model: str, exp: str, device):
        import torch
        from configs.registry import get_config
        from experiment_protocol import checkpoint_config
        from models.vla import VLAModel
        from models.vla_train import VLATrainModel
        from envs.aloha_env import AlohaAgent

        record, checkpoint_path, trace_path = record_and_trace(seed, exp)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = checkpoint_config(get_config("aloha", exp), ckpt, "aloha", verify_live_encoder=True)
        cfg.sim_max_steps = ENV_LIMIT
        self.cfg, self.record, self.checkpoint = cfg, record, checkpoint_path
        self.seed, self.model = seed, model
        self.trace_path = trace_path
        self.vlm = VLAModel(cfg)
        self.vlm.vlm.to(device).eval()
        self.head = VLATrainModel(cfg).to(device)
        self.head.load_state_dict(ckpt["state_dict"])
        self.head.eval()
        self.agent = AlohaAgent(self.vlm, self.head, cfg, device, record_attn=False)
        print(f"Loaded {model} seed {seed}, checkpoint={sha256(checkpoint_path)[:12]}, device={device}", flush=True)


def replay_path(env, arm: LoadedArm, pair: dict, model: str, event: dict,
                data_dir: Path, prefix: str, runtime: dict, runtime_id: str,
                lock_sha256: str, script_sha256: str) -> dict:
    import torch
    import gymnasium as gym
    from data.aloha import resize_frame
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
    from experiment_protocol import seed_everything

    seed, start = pair["training_seed"], pair["initial_state_id"]
    record = arm.record
    by_state = {int(ep["initial_state_id"]): (i, ep) for i, ep in enumerate(record["episodes"])}
    if start not in by_state:
        raise ValueError(f"Missing episode result {seed}/{model}/{start}")
    episode_index, episode = by_state[start]
    trace = np.load(arm.trace_path, allow_pickle=False)
    try:
        if int(trace["initial_state_ids"][episode_index]) != start:
            raise ValueError(f"Archive order mismatch {seed}/{model}/{start}")
        tprefix = f"ep{episode_index:04d}_"
        actions = np.asarray(trace[tprefix + "action"], dtype=np.float32)
        states = np.asarray(trace[tprefix + "state"], dtype=np.float32)
        next_states = np.asarray(trace[tprefix + "next_state"], dtype=np.float32)
        rewards = np.asarray(trace[tprefix + "reward"], dtype=np.int16)
    finally:
        trace.close()
    saved_steps = int(episode["steps"])
    s10 = int(event["sustained_pickup_10_confirmation_step"])
    target_step = s10 + WINDOW_ACTIONS
    if target_step > ENV_LIMIT or len(actions) != saved_steps or not (
            len(states) == len(next_states) == len(rewards) == saved_steps):
        raise ValueError(f"Window/prefix length invariant failed {seed}/{model}/{start}")
    key = f"s{seed}_start{start}_{model.lower()}.json"
    result_path = data_dir / "records" / prefix / key
    signature = hashlib.sha256(json.dumps({
        "seed": seed, "start": start, "model": model, "s10": s10,
        "checkpoint": record["selected_checkpoint_sha256"],
        "trace_sha256": record["trajectory"]["sha256"], "window": WINDOW_ACTIONS,
        "runtime_id": runtime_id, "cohort_lock_sha256": lock_sha256,
        "script_sha256": script_sha256,
    }, sort_keys=True).encode()).hexdigest()
    if result_path.exists():
        prior = json.loads(result_path.read_text(encoding="utf-8"))
        if prior.get("input_signature") != signature:
            raise ValueError(f"Refusing stale resumable record: {result_path}")
        if prior.get("status") in ("complete", "censored"):
            return prior
        raise RuntimeError(f"Previous failed attempt recorded; inspect and rerun with --retry-failed: {result_path}")

    obs, _ = env.reset(seed=int(episode["environment_seed"]))
    physics = env.unwrapped._env.physics
    reset_state = _mujoco_state_sha256(physics.data)
    reset_image = _observation_image_sha256(obs["pixels"]["top"])
    reset_ok = (reset_state == episode["initial_state_sha256"]
                and reset_image == episode["initial_observation_sha256"]
                and np.allclose(obs["agent_pos"], states[0], atol=1e-6, rtol=0))
    seed_everything(int(episode["policy_sampling_seed"]))
    arm.agent.reset()
    if not reset_ok:
        row = {
            "schema": 1, "status": "prefix_parity_failed", "training_seed": seed,
            "initial_state_id": start, "backbone": model, "input_signature": signature,
            "runtime": runtime, "runtime_id": runtime_id,
            "cohort_lock_sha256": lock_sha256, "script_sha256": script_sha256,
            "baseline_success": bool(episode["is_success"]),
            "baseline_r4_step": int(event["first_r4_step"]) if event.get("first_r4_step") else None,
            "baseline_r4_elapsed_after_s10": (int(event["first_r4_step"]) - s10
                                                if event.get("first_r4_step") else None),
            "saved_episode_steps": saved_steps,
            "prefix_parity": False, "parity_failure_step": 0,
            "failure_reason": "initial MuJoCo state, top-camera image, or initial robot state differs",
            "expected_initial_state_sha256": episode["initial_state_sha256"],
            "observed_initial_state_sha256": reset_state,
            "expected_initial_image_sha256": episode["initial_observation_sha256"],
            "observed_initial_image_sha256": reset_image,
            "s10_confirmation_step": s10, "target_action_step": target_step,
        }
        atomic_json(result_path, row)
        return row

    max_original_diff = 0.0
    max_original_state_diff = 0.0
    verified_prefix_steps = 0
    consecutive_donor = 0
    observed_s10 = None
    first_r4_step = None
    post_s10_actions = 0
    max_step = max(saved_steps, target_step)
    prefix_failed = None
    started = time.time()
    for absolute_step in range(1, max_step + 1):
        rgb = np.asarray(obs["pixels"]["top"])
        image = resize_frame(rgb, arm.cfg.aloha_img_w, arm.cfg.aloha_img_h)
        state = np.asarray(obs["agent_pos"], dtype=np.float32)
        if absolute_step <= saved_steps:
            state_diff = float(np.max(np.abs(state - states[absolute_step - 1])))
            max_original_state_diff = max(max_original_state_diff, state_diff)
            if state_diff > 1e-6:
                prefix_failed = f"pre-action robot state differs at step {absolute_step}: {state_diff}"
                break
        action = arm.agent.act(image, state).astype(np.float32)
        if absolute_step <= saved_steps:
            action_diff = float(np.max(np.abs(action - actions[absolute_step - 1])))
            max_original_diff = max(max_original_diff, action_diff)
            if action_diff > 1e-6:
                prefix_failed = f"policy action differs at step {absolute_step}: {action_diff}"
                break
        obs, reward, terminated, truncated, info = env.step(action)
        reward = int(reward)
        if absolute_step <= saved_steps:
            next_diff = float(np.max(np.abs(
                np.asarray(obs["agent_pos"], dtype=np.float32) - next_states[absolute_step - 1])))
            max_original_state_diff = max(max_original_state_diff, next_diff)
            if reward != int(rewards[absolute_step - 1]) or next_diff > 1e-6:
                prefix_failed = (f"saved transition differs at step {absolute_step}: "
                                 f"reward {reward}/{int(rewards[absolute_step - 1])}, state_diff={next_diff}")
                break
            verified_prefix_steps += 1
        donor, receiver, table = contact_state(physics)
        consecutive_donor = consecutive_donor + 1 if donor and not table else 0
        if consecutive_donor == 10:
            live_confirmation = absolute_step
            if observed_s10 is None:
                observed_s10 = live_confirmation
            if observed_s10 != s10:
                prefix_failed = f"S10 confirmation differs: live={observed_s10}, archived={s10}"
                break
        if absolute_step > s10:
            post_s10_actions += 1
        if reward == 4 and first_r4_step is None:
            first_r4_step = absolute_step
        if (terminated or info.get("is_success") or reward == 4) and first_r4_step is None:
            prefix_failed = f"episode terminated without official R4 at step {absolute_step}"
            break
        if (terminated or info.get("is_success") or reward == 4) and absolute_step < saved_steps:
            prefix_failed = f"live R4 termination occurs before archived end at step {absolute_step}"
            break
        if terminated or info.get("is_success") or reward == 4:
            break
        if truncated and absolute_step < target_step and first_r4_step is None:
            break
        if absolute_step >= max_step:
            break

    prefix_ok = prefix_failed is None and verified_prefix_steps == saved_steps
    if not prefix_ok and prefix_failed is None:
        prefix_failed = f"only verified {verified_prefix_steps}/{saved_steps} archived transitions"
    if observed_s10 != s10 and prefix_ok:
        prefix_ok = False
        prefix_failed = f"live S10 confirmation {observed_s10} != archived {s10}"
    event_r4 = int(event["first_r4_step"]) if event.get("first_r4_step") else None
    replayed_baseline_r4 = r4_in_saved_prefix(first_r4_step, saved_steps)
    if prefix_ok and replayed_baseline_r4 != event_r4:
        prefix_ok = False
        prefix_failed = f"archived-prefix R4 step {replayed_baseline_r4} != saved event {event_r4}"
    observed = min(post_s10_actions, WINDOW_ACTIONS)
    outcome = equal_window_outcome(
        first_r4_step - s10 if first_r4_step is not None and first_r4_step > s10 else None,
        observed, WINDOW_ACTIONS)
    if prefix_ok and outcome == "censored_before_window_end":
        status = "censored"
    elif prefix_ok and outcome in ("R4_within_window", "no_R4_full_window"):
        status = "complete"
    else:
        status = "prefix_parity_failed"
    row = {
        "schema": 1, "status": status, "training_seed": seed,
        "initial_state_id": start, "backbone": model, "input_signature": signature,
        "runtime": runtime, "runtime_id": runtime_id,
        "cohort_lock_sha256": lock_sha256, "script_sha256": script_sha256,
        "baseline_success": bool(episode["is_success"]),
        "baseline_r4_step": event_r4,
        "baseline_r4_elapsed_after_s10": event_r4 - s10 if event_r4 is not None else None,
        "saved_episode_steps": saved_steps, "termination_reason": episode["termination_reason"],
        "s10_confirmation_step": s10, "live_s10_confirmation_step": observed_s10,
        "window_actions": WINDOW_ACTIONS, "window_seconds": WINDOW_ACTIONS * DT_SEC,
        "equal_window_end_step": target_step,
        "equal_window_outcome": outcome,
        "equal_window_r4_step": first_r4_step if first_r4_step is not None and first_r4_step <= target_step else None,
        "equal_window_r4_elapsed": first_r4_step - s10 if first_r4_step is not None and first_r4_step <= target_step else None,
        "post_s10_actions_observed": observed,
        "replay_actions_total": absolute_step if 'absolute_step' in locals() else 0,
        "archived_prefix_steps_expected": saved_steps,
        "archived_prefix_steps_verified": verified_prefix_steps,
        "prefix_parity": prefix_ok,
        "max_action_abs_difference": max_original_diff,
        "max_state_abs_difference": max_original_state_diff,
        "parity_failure_reason": prefix_failed,
        "initial_state_sha256": reset_state,
        "initial_observation_sha256": reset_image,
        "policy_sampling_seed": int(episode["policy_sampling_seed"]),
        "environment_seed": int(episode["environment_seed"]),
        "checkpoint_sha256": record["selected_checkpoint_sha256"],
        "replay_wall_seconds": round(time.time() - started, 3),
        "conditioning": "post-policy subset: both heads attained 10-step sustained pickup",
    }
    atomic_json(result_path, row)
    return row


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def prepare_env():
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import gymnasium as gym
    import gym_aloha  # noqa: F401

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=ENV_LIMIT, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    return env


def run_selected(pairs: list[dict], event_index: dict, data_dir: Path, prefix: str,
                 retry_failed: bool = False) -> list[dict]:
    import torch
    from scripts.evaluate import deterministic_inference

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    deterministic_inference()
    if not torch.cuda.is_available():
        raise RuntimeError("This locked experiment must run on GPU; CUDA is unavailable")
    runtime = runtime_details()
    if (runtime["torch"] != "2.10.0" or runtime["transformers"] != "4.57.6"
            or runtime["huggingface_hub"] != "0.36.0"):
        raise RuntimeError(f"Incompatible analysis runtime: {runtime}; use the overlay launcher")
    runtime_id = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
    lock_sha256 = sha256(OUT / "cohort_lock.json")
    script_sha256 = sha256(Path(__file__).resolve())
    device = torch.device("cuda")
    env = prepare_env()
    rows = []
    try:
        done = 0
        for seed in SEEDS:
            seed_pairs = [p for p in pairs if p["training_seed"] == seed]
            for model, exp in MODELS:
                pending = []
                for pair in seed_pairs:
                    start = pair["initial_state_id"]
                    path = data_dir / "records" / prefix / f"s{seed}_start{start}_{model.lower()}.json"
                    if not path.exists():
                        pending.append((pair, path))
                        continue
                    prior = json.loads(path.read_text(encoding="utf-8"))
                    if prior.get("status") == "complete":
                        if (prior.get("cohort_lock_sha256") != lock_sha256
                                or prior.get("script_sha256") != script_sha256
                                or prior.get("runtime_id") != runtime_id):
                            if retry_failed:
                                path.rename(path.with_suffix(f".stale_{int(time.time())}.json"))
                                pending.append((pair, path))
                            else:
                                raise ValueError(f"Resumable row code/input/runtime mismatch: {path}")
                        else:
                            rows.append(prior)
                            done += 1
                    elif retry_failed:
                        path.rename(path.with_suffix(f".retry_{int(time.time())}.json"))
                        pending.append((pair, path))
                    else:
                        print(f"SKIP recorded {prior.get('status')} {seed}/{start}/{model}; use --retry-failed to retry", flush=True)
                        rows.append(prior)
                        done += 1
                if not pending:
                    continue
                active = LoadedArm(seed, model, exp, device)
                for pair, path in pending:
                    start = pair["initial_state_id"]
                    event = pair["events"][model]
                    baseline_outcome = "R4" if bool(event["r4_observed"]) else "no_R4"
                    try:
                        row = replay_path(env, active, pair, model, event, data_dir, prefix,
                                          runtime, runtime_id, lock_sha256, script_sha256)
                    except Exception as exc:
                        baseline_r4 = int(event["first_r4_step"]) if event.get("first_r4_step") else None
                        failure = {
                            "schema": 1, "status": "runtime_error", "training_seed": seed,
                            "initial_state_id": start, "backbone": model,
                            "baseline_success": bool(event["r4_observed"]),
                            "baseline_r4_step": baseline_r4,
                            "baseline_r4_elapsed_after_s10": baseline_r4 - int(event["sustained_pickup_10_confirmation_step"])
                                if baseline_r4 is not None else None,
                            "s10_confirmation_step": int(event["sustained_pickup_10_confirmation_step"]),
                            "saved_episode_steps": int(event["steps_replayed"]),
                            "equal_window_outcome": "replay_failed_unverified",
                            "post_s10_actions_observed": 0, "prefix_parity": False,
                            "archived_prefix_steps_expected": int(event["steps_replayed"]),
                            "archived_prefix_steps_verified": 0,
                            "runtime": runtime, "runtime_id": runtime_id,
                            "cohort_lock_sha256": lock_sha256, "script_sha256": script_sha256,
                            "error_type": type(exc).__name__, "error": str(exc),
                        }
                        atomic_json(path, failure)
                        print(f"ERROR recorded {seed}/{start}/{model}: {type(exc).__name__}: {exc}", flush=True)
                        raise
                    row["baseline_outcome"] = baseline_outcome
                    atomic_json(path, row)
                    rows.append(row)
                    done += 1
                    print(f"{prefix} {done}/{len(pairs)*2}: seed={seed} start={start} {model} "
                          f"status={row['status']} equal={row.get('equal_window_outcome')} "
                          f"postS10={row.get('post_s10_actions_observed')}/160 "
                          f"prefix={row.get('archived_prefix_steps_verified')}/{row.get('archived_prefix_steps_expected')}",
                          flush=True)
                del active
                torch.cuda.empty_cache()
        return rows
    finally:
        env.close()


def summarize(data_dir: Path, prefix: str, pairs: list[dict]) -> list[dict]:
    records = []
    record_dir = data_dir / "records" / prefix
    for pair in pairs:
        seed, start = pair["training_seed"], pair["initial_state_id"]
        for model, _ in MODELS:
            path = record_dir / f"s{seed}_start{start}_{model.lower()}.json"
            if not path.is_file():
                raise ValueError(f"Missing current path record: {path}")
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("schema") != 1:
                raise ValueError(f"Unsupported path record schema: {path}")
            records.append(row)
    expected = len(pairs) * 2
    if len(records) != expected:
        raise ValueError(f"Expected {expected} resumable path records, found {len(records)}")
    return records


def build_results(rows: list[dict], pairs: list[dict], out: Path) -> None:
    path_index = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r for r in rows}
    pair_rows = []
    model_rows = []
    for p in pairs:
        seed, start = p["training_seed"], p["initial_state_id"]
        g = path_index[(seed, start, "GR00T")]
        q = path_index[(seed, start, "Qwen")]
        pair_equal = pair_outcome(
            g.get("equal_window_outcome", "replay_failed_unverified") if g.get("prefix_parity") else "replay_failed_unverified",
            q.get("equal_window_outcome", "replay_failed_unverified") if q.get("prefix_parity") else "replay_failed_unverified")
        pair_rows.append({
            "training_seed": seed, "initial_state_id": start,
            "baseline_paired_outcome": next((x for x in ("Both R4", "GR00T only", "Qwen only", "Neither R4")
                if (x == "Both R4" and g["baseline_success"] and q["baseline_success"])
                or (x == "GR00T only" and g["baseline_success"] and not q["baseline_success"])
                or (x == "Qwen only" and q["baseline_success"] and not g["baseline_success"])
                or (x == "Neither R4" and not g["baseline_success"] and not q["baseline_success"])), "Unknown"),
            "equal_window_paired_outcome": pair_equal,
            "groot_equal_window_r4_elapsed": g["equal_window_r4_elapsed"],
            "qwen_equal_window_r4_elapsed": q["equal_window_r4_elapsed"],
            "both_paths_prefix_verified": bool(g["prefix_parity"] and q["prefix_parity"]),
        })
        for model, record in (("GR00T", g), ("Qwen", q)):
            validated = bool(record.get("prefix_parity"))
            equal_outcome = (record.get("equal_window_outcome", "replay_failed_unverified")
                             if validated else "replay_failed_unverified")
            baseline_after_window = (validated and bool(record["baseline_success"])
                                     and record.get("baseline_r4_elapsed_after_s10") is not None
                                     and int(record["baseline_r4_elapsed_after_s10"]) > WINDOW_ACTIONS)
            new_r4 = validated and not bool(record["baseline_success"]) and equal_outcome == "R4_within_window"
            model_rows.append({
                "training_seed": seed, "initial_state_id": start, "backbone": model,
                "baseline_r4": bool(record["baseline_success"]),
                "equal_window_outcome": equal_outcome,
                "attempted_equal_window_outcome": record.get("equal_window_outcome"),
                "equal_window_r4": validated and equal_outcome == "R4_within_window",
                "baseline_success_retained_within_window": bool(record["baseline_success"])
                    and validated and equal_outcome == "R4_within_window",
                "baseline_r4_outside_window": baseline_after_window,
                "new_r4_after_extension": new_r4,
                "new_r4_post400_rescue": new_r4 and record.get("equal_window_r4_step") is not None
                    and int(record["equal_window_r4_step"]) > ORIGINAL_LIMIT,
                "baseline_failure_no_equal_window_r4": (not bool(record["baseline_success"]))
                    and validated and equal_outcome == "no_R4_full_window",
                "censored": equal_outcome == "censored_before_window_end",
                "replay_unverified": not validated,
                "equal_window_r4_elapsed": record.get("equal_window_r4_elapsed"),
                "post_s10_actions_observed": record.get("post_s10_actions_observed", 0),
                "prefix_parity": record["prefix_parity"],
            })
    if len(pair_rows) != len(pairs):
        raise ValueError("Pair outcome count mismatch")
    write_csv(out / "pair_outcomes.csv", pair_rows)
    write_csv(out / "path_outcomes.csv", model_rows)

    pair_summary = []
    model_summary = []
    for seed in SEEDS:
        group = [r for r in pair_rows if int(r["training_seed"]) == seed]
        counts = Counter(r["equal_window_paired_outcome"] for r in group)
        baseline_counts = Counter(r["baseline_paired_outcome"] for r in group)
        pair_summary.append({"training_seed": seed, "pairs_n": len(group),
                             "baseline_both_r4": baseline_counts["Both R4"],
                             "baseline_groot_only_r4": baseline_counts["GR00T only"],
                             "baseline_qwen_only_r4": baseline_counts["Qwen only"],
                             "baseline_neither_r4": baseline_counts["Neither R4"],
                             "both_r4": counts["Both R4"], "groot_only_r4": counts["GR00T only"],
                             "qwen_only_r4": counts["Qwen only"], "neither_r4": counts["Neither R4"],
                             "censored_pairs": counts["Censored pair"],
                             "unverified_pairs": counts["Unverified pair"]})
        for model in ("GR00T", "Qwen"):
            paths = [r for r in model_rows if int(r["training_seed"]) == seed and r["backbone"] == model]
            model_summary.append({
                "training_seed": seed, "backbone": model, "matched_starts_n": len(paths),
                "baseline_r4": sum(r["baseline_r4"] for r in paths),
                "equal_window_r4": sum(r["equal_window_r4"] for r in paths),
                "baseline_r4_retained_inside_window": sum(r["baseline_success_retained_within_window"] for r in paths),
                "baseline_r4_after_window": sum(r["baseline_r4_outside_window"] for r in paths),
                "new_r4_from_baseline_failures": sum(r["new_r4_after_extension"] for r in paths),
                "new_r4_rescued_after_step_400": sum(r["new_r4_post400_rescue"] for r in paths),
                "baseline_fail_no_equal_window_r4": sum(r["baseline_failure_no_equal_window_r4"] for r in paths),
                "censored_paths": sum(r["censored"] for r in paths),
                "unverified_paths": sum(r["replay_unverified"] for r in paths),
                "prefix_parity_failures": sum(not r["prefix_parity"] for r in paths),
            })
    write_csv(out / "paired_summary_by_seed.csv", pair_summary)
    write_csv(out / "model_changes_by_seed.csv", model_summary)

    transitions = []
    for seed in SEEDS:
        seed_pairs = [r for r in pair_rows if int(r["training_seed"]) == seed]
        for baseline in ("Both R4", "GR00T only", "Qwen only", "Neither R4"):
            for equal in ("Both R4", "GR00T only", "Qwen only", "Neither R4", "Censored pair", "Unverified pair"):
                transitions.append({"training_seed": seed, "baseline_pair_outcome": baseline,
                                    "equal_window_pair_outcome": equal,
                                    "matched_pairs_n": sum(r["baseline_paired_outcome"] == baseline
                                                           and r["equal_window_paired_outcome"] == equal
                                                           for r in seed_pairs)})
    write_csv(out / "pair_transition_by_seed.csv", transitions)

    colors = {"Both R4": "#4c9f70", "GR00T only": "#2878a8", "Qwen only": "#d17b2e",
              "Neither R4": "#999999", "Censored pair": "#c44e52", "Unverified pair": "#7656a3"}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    categories = list(colors)
    y = np.arange(len(SEEDS))
    left = np.zeros(len(SEEDS))
    for category in categories:
        field = {
            "Both R4": "both_r4", "GR00T only": "groot_only_r4", "Qwen only": "qwen_only_r4",
            "Neither R4": "neither_r4", "Censored pair": "censored_pairs",
            "Unverified pair": "unverified_pairs"}[category]
        vals = np.array([next(r[field] for r in pair_summary if r["training_seed"] == seed)
                         for seed in SEEDS], dtype=float)
        ax.barh(y, vals, left=left, color=colors[category], label=category, height=0.62)
        for yi, (value, start_x) in enumerate(zip(vals, left)):
            if value >= 5:
                ax.text(start_x + value / 2, yi, f"{int(value)}", ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
        left += vals
    ax.set_yticks(y, [f"Seed {s} (n={EXPECTED_PAIRS_BY_SEED[s]})" for s in SEEDS])
    ax.invert_yaxis()
    ax.set_xlabel("Matched starts")
    ax.set_title("Official R4 outcomes within the same 160-action post-S10 window")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.37), frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "equal_window_pair_outcomes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    line_colors = {"GR00T": "#2878a8", "Qwen": "#d17b2e"}
    for model in ("GR00T", "Qwen"):
        paths = [r for r in model_rows if r["backbone"] == model and r["prefix_parity"]
                 and r["equal_window_outcome"] in ("R4_within_window", "no_R4_full_window")]
        event_times = [int(r["equal_window_r4_elapsed"]) for r in paths if r["equal_window_r4_elapsed"] is not None]
        counts = np.array([sum(t <= step for t in event_times) for step in range(WINDOW_ACTIONS + 1)])
        rate = counts / max(len(paths), 1)
        ax.plot(np.arange(WINDOW_ACTIONS + 1) * DT_SEC, rate * 100,
                color=line_colors[model], linewidth=2.4,
                label=f"{model} (n={len(paths)} complete paths; R4 by 3.2 s={counts[-1]})")
    ax.set_xlabel("Elapsed time after S10 confirmation (seconds)")
    ax.set_ylabel("Paths reaching official R4 (%)")
    ax.set_title("Cumulative official success within the fixed action budget")
    ax.set_xlim(0, WINDOW_ACTIONS * DT_SEC)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "r4_by_post_s10_time.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    baseline_margins = []
    for model in ("GR00T", "Qwen"):
        for seed in SEEDS:
            recs = [r for r in model_rows if r["backbone"] == model and int(r["training_seed"]) == seed]
            baseline_margins.append({
                "training_seed": seed, "backbone": model,
                "baseline_r4_n": sum(r["baseline_r4"] for r in recs),
                "equal_window_r4_n": sum(r["equal_window_r4"] for r in recs),
                "retained_baseline_r4_n": sum(r["baseline_success_retained_within_window"] for r in recs),
                "baseline_success_after_window_n": sum(r["baseline_r4_outside_window"] for r in recs),
                "new_r4_from_baseline_failures_n": sum(r["new_r4_after_extension"] for r in recs),
                "new_r4_post400_rescues_n": sum(r["new_r4_post400_rescue"] for r in recs),
                "baseline_failure_no_equal_window_r4_n": sum(r["baseline_failure_no_equal_window_r4"] for r in recs),
                "censored_n": sum(r["censored"] for r in recs),
            })
    write_csv(out / "gain_loss_new_r4_by_seed.csv", baseline_margins)

    statuses = Counter(r["status"] for r in rows)
    both_succ = sum(r["equal_window_paired_outcome"] == "Both R4" for r in pair_rows)
    gr_only = sum(r["equal_window_paired_outcome"] == "GR00T only" for r in pair_rows)
    q_only = sum(r["equal_window_paired_outcome"] == "Qwen only" for r in pair_rows)
    neither = sum(r["equal_window_paired_outcome"] == "Neither R4" for r in pair_rows)
    summary = {
        "pair_count": len(pair_rows), "path_count": len(rows),
        "status_counts": dict(statuses), "pair_outcomes": {
            "both_r4": both_succ, "groot_only_r4": gr_only,
            "qwen_only_r4": q_only, "neither_r4": neither,
            "censored_pairs": sum(r["equal_window_paired_outcome"] == "Censored pair" for r in pair_rows),
            "unverified_pairs": sum(r["equal_window_paired_outcome"] == "Unverified pair" for r in pair_rows),
        },
        "archived_baseline_r4_count_by_backbone": {
            model: sum(r["baseline_r4"] for r in model_rows if r["backbone"] == model)
            for model in ("GR00T", "Qwen")},
        "equal_window_r4_count_by_backbone": {
            model: sum(r["equal_window_r4"] for r in model_rows if r["backbone"] == model)
            for model in ("GR00T", "Qwen")},
        "all_prefixes_verified": all(bool(r["prefix_parity"]) for r in rows),
        "interpretation": "Descriptive matched-reset result conditional on both policies already attaining S10. Training seeds (n=3) are the independent policy replicates; the 220 paired starts are not 220 independent training replicates.",
        "censoring_rule": "An R4 observed by the 160th post-S10 action is an equal-window success. No R4 is counted only when all 160 actions were observed. A non-R4 path ending earlier is censored and never labeled a fixed-window failure.",
        "baseline_rule": "Archived full-horizon R4 is reported separately. If baseline R4 is later than S10+160 it is not an equal-window success, even if the continuous replay reaches that later baseline R4 after the fixed window.",
        "post_r4_claims": "No claims about grip retention or behavior after R4.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(out, summary, pair_summary, model_summary)


def write_report(out: Path, summary: dict, pair_summary: list[dict], model_summary: list[dict]) -> None:
    lines = [
        "# ALOHA equal post-S10 action budget",
        "",
        "## Question",
        "Does the ALOHA GR00T-versus-Qwen result persist when both policies receive the same 160 actions (3.2 seconds at 20 ms/action) after the verified S10 pickup confirmation?",
        "",
        "## Protocol",
        "The cohort is the 220 matched reset starts where both saved policies previously attained S10: 69, 59, and 92 pairs for training seeds 3, 4, and 5. We rerun each path from its original reset with its locked epoch-250 checkpoint and recorded policy-sampling seed. The same live policy and simulator state run continuously through the longer of the archived horizon and S10+160. Every archived action, robot state, reward, reset state, and reset image is checked before an extension is accepted.",
        "",
        "R4 is the simulator's official success event. R4 by action S10+160 counts as success in the fixed window. A no-R4 outcome requires the full 160 post-S10 actions. If a non-R4 path cannot be observed for all 160 actions, it is censored and is not labeled a fixed-window failure. Archived baseline R4 is retained separately: a baseline R4 after S10+160 is not counted as equal-window success, although continuous replay continues through it to verify the full saved prefix.",
        "",
        "## Results",
        f"Paired outcomes: both R4 {summary['pair_outcomes']['both_r4']}; GR00T only {summary['pair_outcomes']['groot_only_r4']}; Qwen only {summary['pair_outcomes']['qwen_only_r4']}; neither {summary['pair_outcomes']['neither_r4']}; censored pairs {summary['pair_outcomes']['censored_pairs']}.",
        f"Archived baseline R4 counts reconcile to GR00T {summary['archived_baseline_r4_count_by_backbone']['GR00T']}/220 and Qwen {summary['archived_baseline_r4_count_by_backbone']['Qwen']}/220. Fixed-window R4 counts are GR00T {summary['equal_window_r4_count_by_backbone']['GR00T']}/220 and Qwen {summary['equal_window_r4_count_by_backbone']['Qwen']}/220; replay-unverified pairs are reported separately ({summary['pair_outcomes']['unverified_pairs']}).",
        "",
        "| Seed | n | Baseline GR-only | Baseline Qwen-only | Equal-window GR-only | Equal-window Qwen-only | Equal-window both | Equal-window neither | Censored | Unverified |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in pair_summary:
        lines.append(f"| {r['training_seed']} | {r['pairs_n']} | {r['baseline_groot_only_r4']} | {r['baseline_qwen_only_r4']} | {r['groot_only_r4']} | {r['qwen_only_r4']} | {r['both_r4']} | {r['neither_r4']} | {r['censored_pairs']} | {r['unverified_pairs']} |")
    lines.extend([
        "",
        "![Paired outcomes by training seed](equal_window_pair_outcomes.png)",
        "",
        "![Cumulative R4 by elapsed time](r4_by_post_s10_time.png)",
        "",
        "### Baseline-to-equal-window changes",
        "See `gain_loss_new_r4_by_seed.csv`. ‘Baseline success after window’ is an archived R4 that occurred after the shared 160-action budget. ‘New R4’ means the archived policy did not reach R4 in its original 400-action episode, but the same uninterrupted replay reaches R4 by S10+160 after extension. This is a descriptive change for the same trained policy and reset.",
        "",
        "## Limits",
        "This conditions on both policies already attaining S10, so it addresses post-pickup behavior and does not estimate full-cohort success. The 220 reset pairs are clustered under only three training seeds; they are not 220 independent trained policies. The analysis compares an equal action budget, not equal wall-clock computation or matched internal policy replans. It makes no causal claim about why one backbone differs and makes no post-R4 retention claim.",
        "",
        "## Reproduction",
        "Use the existing `vla` Python 3.12/Torch environment and local model/cache assets. The current machine has Transformers 5.3 there, so the wrapper loads the already installed pure-Python Transformers 4.57.6 and Hub 0.36 source from `vla_libero`; all compiled packages stay native to `vla`. No packages are installed or environment changed. First run the horizon-extension smoke, then the 220 matched pairs:",
        "",
        "```powershell",
        "C:\\Users\\SK\\miniconda3\\envs\\vla\\python.exe scripts/analysis/run_aloha_equal_pickup_time_overlay.py --mode smoke",
        "C:\\Users\\SK\\miniconda3\\envs\\vla\\python.exe scripts/analysis/run_aloha_equal_pickup_time_overlay.py --mode all",
        "```",
        "",
        "`--mode all` resumes completed per-path JSON records under ignored `asset/durable/aloha/equal_pickup_time/`; it refuses changed inputs and reports failed/censored records instead of replacing them. `--retry-failed` preserves old failed attempts under a timestamped filename before retrying.",
        "",
        "## Provenance",
        "`cohort_lock.json` hashes the cohort source, final-test results, trajectories, checkpoints, replay-validation table, inference/simulator source files, and Gym-Aloha package assets. `manifest.json` records the exact Python/Torch/Transformers/Hub/MuJoCo/GPU runtime, both package source origins, and hashes of the analysis scripts, tracked outputs, and resumable path records.",
    ])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(out: Path, data_dir: Path, prefix: str) -> None:
    outputs = [p for p in out.iterdir() if p.is_file() and p.name != "manifest.json"]
    record_dir = data_dir / "records" / prefix
    records = sorted(p for p in record_dir.glob("*.json")
                     if ".stale_" not in p.name and ".retry_" not in p.name) if record_dir.exists() else []
    archived_attempts = sorted(p for p in record_dir.glob("*.json")
                               if ".stale_" in p.name or ".retry_" in p.name) if record_dir.exists() else []
    manifest = {
        "study_id": STUDY, "plan_id": PLAN, "mode_prefix": prefix,
        "script": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha256(Path(__file__))},
        "overlay_launcher": {"path": (ROOT / "scripts" / "analysis" / "run_aloha_equal_pickup_time_overlay.py").relative_to(ROOT).as_posix(),
                             "sha256": sha256(ROOT / "scripts" / "analysis" / "run_aloha_equal_pickup_time_overlay.py")},
        "locked_cohort_sha256": sha256(OUT / "cohort_lock.json"),
        "resumable_path_record_count": len(records),
        "resumable_path_records": {p.name: sha256(p) for p in records},
        "archived_attempt_count": len(archived_attempts),
        "archived_attempts": {p.name: sha256(p) for p in archived_attempts},
        "runtime": runtime_details(),
        "outputs": {p.name: sha256(p) for p in outputs},
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lock", "smoke", "all", "summarize"), required=True)
    parser.add_argument("--smoke-pair", default="3:10008", help="seed:initial_state_id")
    parser.add_argument("--retry-failed", action="store_true", help="Archive and retry recorded non-complete paths")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args(argv)
    self_check()
    pairs, event_index = load_cohort()
    locked_cohort_artifacts(pairs)
    if args.mode == "lock":
        print(f"Locked {len(pairs)} pairs -> {OUT / 'locked_cohort.csv'}", flush=True)
        return
    if args.mode == "smoke":
        seed_text, start_text = args.smoke_pair.split(":", 1)
        wanted = (int(seed_text), int(start_text))
        selected = [p for p in pairs if (p["training_seed"], p["initial_state_id"]) == wanted]
        if len(selected) != 1:
            raise ValueError(f"Smoke pair {wanted} not in locked both-S10 cohort")
        # A smoke pair must include an archived non-R4 path whose S10+160 lies
        # beyond the archived horizon, so the extension path is exercised.
        has_extension = any(
            not bool(selected[0]["events"][model]["r4_observed"])
            and int(selected[0]["events"][model]["sustained_pickup_10_confirmation_step"]) + WINDOW_ACTIONS > ORIGINAL_LIMIT
            for model, _ in MODELS)
        if not has_extension:
            raise ValueError(f"Chosen smoke pair does not test beyond-horizon continuation: {wanted}")
        rows = run_selected(selected, event_index, args.data_dir, "smoke", args.retry_failed)
        smoke_out = OUT / "smoke"
        smoke_out.mkdir(parents=True, exist_ok=True)
        write_csv(smoke_out / "smoke_paths.csv", rows)
        (smoke_out / "smoke_status.md").write_text(
            "# Horizon-extension smoke\n\n"
            f"Pair: seed {wanted[0]}, start {wanted[1]}. A non-R4 archived path requires extension beyond the 400-action limit.\n\n"
            + "\n".join(f"- {r['backbone']}: status `{r['status']}`, outcome `{r.get('equal_window_outcome')}`, "
                          f"prefix {r.get('archived_prefix_steps_verified')}/{r.get('archived_prefix_steps_expected')}, "
                          f"post-S10 actions {r.get('post_s10_actions_observed')}/160." for r in rows)
            + "\n", encoding="utf-8")
        write_manifest(smoke_out, args.data_dir, "smoke")
        print(f"Smoke outputs -> {smoke_out}", flush=True)
        return
    prefix = "all"
    if args.mode == "all":
        print(f"Starting/resuming {len(pairs)} matched pairs / {len(pairs)*2} paths on CUDA; outputs in {args.data_dir}", flush=True)
        run_selected(pairs, event_index, args.data_dir, prefix, args.retry_failed)
    rows = summarize(args.data_dir, prefix, pairs)
    build_results(rows, pairs, OUT)
    write_manifest(OUT, args.data_dir, prefix)
    print(f"Analysis outputs -> {OUT}; resumable paths={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
