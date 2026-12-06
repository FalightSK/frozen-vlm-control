"""Capture exact ALOHA S10 inputs and compare matched head predictions.

Saved actions are replayed only to reconstruct observations. The inference
mode queries both native backbone+head pairs on each same image/state input
with an explicit shared flow-noise tensor. Predicted actions are never stepped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch = None  # Loaded only for the GPU inference mode; capture/tests need no Torch.
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "analysis" / "aloha_matched_action_probe"
DEFAULT_HF_OVERLAY_ROOT = Path(r"C:\Users\SK\miniconda3\envs\vla_libero\Lib\site-packages")
STUDY, PLAN = "aloha_progression_250_v1", "415a08a2c6f2"
PAIR_CSV = ROOT / "docs" / "analysis" / "aloha_equal_pickup_time" / "pair_outcomes.csv"
PATH_CSV = ROOT / "docs" / "analysis" / "aloha_equal_window_residuals" / "residual_path_metrics.csv"
EVENT_CSV = ROOT / "docs" / "analysis" / "aloha_handover" / "episode_handover_events.csv"
ANCHOR_CSV = ROOT / "docs" / "analysis" / "stage5" / "checkpoint_anchor_alignment.csv"
ANCHOR_SUMMARY = ROOT / "docs" / "analysis" / "stage5" / "checkpoint_alignment_summary.json"
MODELS = {"GR00T": ("exp05", "groot_transfer"), "Qwen": ("exp06", "qwen3vl_transfer")}
SEEDS = (3, 4, 5)
EXPECTED_CASES = {
    (3, "GR00T only"): 10120, (3, "Qwen only"): 10067,
    (4, "GR00T only"): 10103, (4, "Qwen only"): 10048,
    (5, "GR00T only"): 10016, (5, "Qwen only"): 10007,
}
CHUNK, DISPATCH, NOISE_SEED_BASE = 16, 8, 20261126
ANCHOR_ROLES = ("min_validation_loss", "best_dev_probe", "fixed_epoch250")
TASK_TEXT = "Pick up the cube with the right arm and transfer it to the left arm."


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lock_path_label(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return f"external:{path.as_posix()}"


def hash_array(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(value)
    header = json.dumps((arr.shape, arr.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + arr.tobytes()).hexdigest()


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


def truth(value) -> bool:
    return value is True or value == 1 or (isinstance(value, str) and value.lower() == "true")


def native_replan_offset(action_step: int, inference_horizon: int = DISPATCH) -> int:
    return (-int(action_step)) % int(inference_horizon)


def select_cases(pair_rows: list[dict], path_rows: list[dict]) -> list[dict]:
    """Choose lowest reset ID per seed/direction with winner R4 archive-visible."""
    by_path = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
               for r in path_rows}
    if len(by_path) != len(path_rows):
        raise ValueError("Duplicate path metric key")
    selected = []
    for seed in SEEDS:
        for direction in ("GR00T only", "Qwen only"):
            winner = "GR00T" if direction == "GR00T only" else "Qwen"
            candidates = []
            for pair in pair_rows:
                if (int(pair["training_seed"]) != seed
                        or pair["equal_window_paired_outcome"] != direction
                        or not truth(pair["both_paths_prefix_verified"])):
                    continue
                start = int(pair["initial_state_id"])
                other = "Qwen" if winner == "GR00T" else "GR00T"
                winner_path, other_path = by_path[(seed, start, winner)], by_path[(seed, start, other)]
                for path in (winner_path, other_path):
                    if not truth(path["prefix_replay_verified"]):
                        raise ValueError(f"Candidate path not replay-verified: {seed}/{start}")
                if (not truth(winner_path["r4_inside_archived_common_horizon"])
                        or truth(winner_path["archive_limited_before_nominal_horizon"])):
                    continue
                r4_elapsed = int(winner_path["equal_window_r4_elapsed"])
                if any(int(path["common_archived_horizon_steps"]) != r4_elapsed
                       for path in (winner_path, other_path)):
                    raise ValueError(f"Visible winner R4 lacks shared horizon: {seed}/{start}")
                candidates.append(start)
            if not candidates:
                raise ValueError(f"No fully archived R4 candidate for {seed}/{direction}")
            start = min(candidates)
            if start != EXPECTED_CASES[(seed, direction)]:
                raise ValueError(f"Locked selector changed for {seed}/{direction}: {start}")
            winner_path = by_path[(seed, start, winner)]
            selected.append({
                "case_id": f"s{seed}_{'g' if winner == 'GR00T' else 'q'}_{start}",
                "training_seed": seed, "initial_state_id": start,
                "winner_direction": direction, "winner_backbone": winner,
                "winner_r4_elapsed_after_s10": int(winner_path["equal_window_r4_elapsed"]),
                "eligible_candidate_count": len(candidates),
                "selector": "lowest initial_state_id among verified pairs with winner R4 visible in common saved horizon",
            })
    return selected


def choose_anchors() -> list[dict]:
    """Lock min-loss, best dev-probe, and fixed epoch-250 anchors."""
    summary = json.loads(ANCHOR_SUMMARY.read_text(encoding="utf-8"))
    source_rows = [r for r in read_csv(ANCHOR_CSV) if r["dataset"] == "aloha"]
    selected = []
    for backbone, (exp, run_name) in MODELS.items():
        matching = [r for r in source_rows if r["experiment"] == exp and r["backbone"] == backbone]
        for seed in SEEDS:
            rows = [r for r in matching if int(r["training_seed"]) == seed]
            if len(rows) != 11:
                raise ValueError(f"Expected 11 saved anchors for {backbone}/seed{seed}")
            head = next(h for h in summary["heads"]
                        if h["dataset"] == "aloha" and h["experiment"] == exp
                        and int(h["training_seed"]) == seed)
            low = min(rows, key=lambda r: float(r["validation_loss"]))
            best_sr = max(float(r["development_success"]) for r in rows)
            best = min((r for r in rows if float(r["development_success"]) == best_sr),
                       key=lambda r: int(r["epoch"]))
            fixed = next(r for r in rows if int(r["epoch"]) == 250)
            if (int(low["epoch"]) != int(head["minimum_validation_loss_epoch"])
                    or int(best["epoch"]) != int(head["best_development_epoch_earliest_tie"])):
                raise ValueError(f"Stage-5 anchor summary mismatch for {backbone}/seed{seed}")
            for role, row in (("min_validation_loss", low), ("best_dev_probe", best),
                              ("fixed_epoch250", fixed)):
                selected.append({
                    "backbone": backbone, "experiment": exp, "training_seed": seed,
                    "anchor_role": role, "checkpoint_epoch": int(row["epoch"]),
                    "validation_loss": float(row["validation_loss"]),
                    "development_success": float(row["development_success"]),
                    "development_episodes": int(row["development_episodes"]),
                    "probe_purpose": row["probe_purpose"], "run_name": run_name,
                })
    return selected


def anchor_paths(anchor: dict) -> tuple[Path, Path]:
    exp, _ = MODELS[anchor["backbone"]]
    seed, epoch = int(anchor["training_seed"]), int(anchor["checkpoint_epoch"])
    tag = "selection_epoch_000250" if epoch == 250 else f"progress_epoch_{epoch:06d}"
    base = ROOT / "asset" / "durable" / "aloha"
    checkpoint = (base / "evaluation_checkpoints" / STUDY / PLAN / "aloha" / exp
                  / f"seed_{seed:03d}" / f"{tag}.pt")
    result = (base / "evaluation_results" / STUDY / PLAN / "aloha" / exp
              / f"seed_{seed:03d}" / f"{tag}.json")
    return checkpoint, result


def validate_anchor_files(anchors: list[dict]) -> list[dict]:
    for anchor in anchors:
        checkpoint, result = anchor_paths(anchor)
        if not checkpoint.is_file() or not result.is_file():
            raise FileNotFoundError(checkpoint)
        report = json.loads(result.read_text(encoding="utf-8"))
        expected = report.get("checkpoint_sha256")
        expected_backbone = "groot" if anchor["backbone"] == "GR00T" else "qwen3vl"
        if (int(report.get("checkpoint_epoch", -1)) != anchor["checkpoint_epoch"]
                or int(report.get("training_seed", -1)) != anchor["training_seed"]
                or report.get("backbone") != expected_backbone
                or report.get("purpose") not in ("progress_probe", "development_selection")
                or not expected or sha256(checkpoint) != expected
                or abs(float(report["success_rate"]) - anchor["development_success"]) > 1e-12):
            raise ValueError(f"Anchor result/checkpoint mismatch: {result}")
        anchor["checkpoint_path"] = checkpoint.relative_to(ROOT).as_posix()
        anchor["checkpoint_sha256"] = expected
        anchor["result_path"] = result.relative_to(ROOT).as_posix()
        anchor["result_sha256"] = sha256(result)
        anchor["checkpoint_purpose"] = report["purpose"]
    return anchors


def capture_inputs(cases: list[dict]) -> tuple[list[dict], np.ndarray, np.ndarray, list[Path]]:
    """Reconstruct path-specific post-S10 observations and verify every saved step."""
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import mujoco
    from PIL import Image
    from data.aloha.dataset import resize_frame
    from envs.aloha_env import _mujoco_state_sha256, _observation_image_sha256
    from scripts.analysis.analyze_aloha_r4_failures import clearances_cm
    from scripts.analysis.analyze_aloha_handover import read_replay_tables
    from scripts.analysis.analyze_aloha_equal_window_residuals import contacts
    from scripts.analysis.run_aloha_equal_pickup_time import record_and_trace

    event_rows, validations, _, _ = read_replay_tables()
    event_by_key = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                    for r in event_rows}
    valid_by_key = {(int(r["training_seed"]), int(r["initial_state_id"]), r["backbone"]): r
                    for r in validations}
    records, traces, episode_indices = {}, {}, {}
    for seed in SEEDS:
        for backbone, (exp, _) in MODELS.items():
            record, _, trace = record_and_trace(seed, exp)
            records[(seed, backbone)], traces[(seed, backbone)] = record, trace
            with np.load(trace, allow_pickle=False) as archive:
                episode_indices[(seed, backbone)] = {
                    int(value): i for i, value in enumerate(archive["initial_state_ids"])
                }

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    physics = env.unwrapped._env.physics
    physics.model.vis.quality.offsamples = 0
    cube_geom = int(physics.model.name2id("red_box", "geom"))
    receiver_geom = int(physics.model.name2id("vx300s_left/10_left_gripper_finger", "geom"))
    distance_model = physics.model.copy().ptr
    distance_data = mujoco.MjData(distance_model)
    rows, images, states, trace_paths = [], [], [], []
    try:
        for case in cases:
            seed, start = int(case["training_seed"]), int(case["initial_state_id"])
            for source_backbone in ("GR00T", "Qwen"):
                key = (seed, start, source_backbone)
                if valid_by_key[key]["replay_status"] != "passed":
                    raise ValueError(f"Earlier replay QA failed for {key}")
                result, trace = records[(seed, source_backbone)], traces[(seed, source_backbone)]
                idx = episode_indices[(seed, source_backbone)][start]
                episode = next(e for e in result["episodes"] if int(e["initial_state_id"]) == start)
                with np.load(trace, allow_pickle=False) as archive:
                    prefix = f"ep{idx:04d}_"
                    actions = np.asarray(archive[prefix + "action"], dtype=np.float32)
                    saved_states = np.asarray(archive[prefix + "state"], dtype=np.float32)
                    saved_next = np.asarray(archive[prefix + "next_state"], dtype=np.float32)
                    rewards = np.asarray(archive[prefix + "reward"], dtype=np.int16)
                if not (len(actions) == len(saved_states) == len(saved_next) == len(rewards)
                        == int(episode["steps"])):
                    raise ValueError(f"Saved path lengths disagree for {key}")
                event = event_by_key[key]
                s10 = int(event["sustained_pickup_10_confirmation_step"])
                if s10 <= 0 or s10 > len(actions):
                    raise ValueError(f"Invalid S10 step for {key}")
                obs, _ = env.reset(seed=int(episode["environment_seed"]))
                if (_mujoco_state_sha256(physics.data) != episode["initial_state_sha256"]
                        or _observation_image_sha256(obs["pixels"]["top"])
                        != episode["initial_observation_sha256"]
                        or not np.allclose(obs["agent_pos"], saved_states[0], atol=1e-6, rtol=0)):
                    raise ValueError(f"Reset parity failed for {key}")
                run, confirmation = 0, None
                reward_s10 = None
                contact_s10 = None
                for action_step in range(1, s10 + 1):
                    if not np.allclose(obs["agent_pos"], saved_states[action_step - 1],
                                       atol=1e-6, rtol=0):
                        raise ValueError(f"Saved pre-action state mismatch: {key}/{action_step}")
                    obs, reward, terminated, truncated, _ = env.step(actions[action_step - 1])
                    reward = int(reward)
                    if (reward != int(rewards[action_step - 1])
                            or np.max(np.abs(np.asarray(obs["agent_pos"], dtype=np.float32)
                                             - saved_next[action_step - 1])) > 1e-6):
                        raise ValueError(f"Saved action transition mismatch: {key}/{action_step}")
                    donor, receiver, table = contacts(physics)
                    expected = (4 if receiver and not table else 3 if receiver else
                                2 if donor and not table else 1 if donor else 0)
                    if reward != expected:
                        raise ValueError(f"Contact/reward mismatch: {key}/{action_step}")
                    run = run + 1 if donor and not table else 0
                    if run >= 10 and confirmation is None:
                        confirmation = action_step
                    if action_step == s10:
                        reward_s10, contact_s10 = reward, (donor, receiver, table)
                    if (terminated or truncated) and action_step < s10:
                        raise ValueError(f"Environment ended before S10 for {key}")
                if confirmation != s10 or contact_s10 is None or not contact_s10[0]:
                    raise ValueError(f"S10 event failed parity for {key}")
                donor, receiver, table = contact_s10
                gap = None
                if not receiver and not table:
                    gap = clearances_cm(mujoco, distance_model, distance_data,
                                        physics.data, cube_geom, receiver_geom)
                image = resize_frame(obs["pixels"]["top"], 320, 240)
                pixels = np.asarray(image, dtype=np.uint8)
                state = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
                obs_id = f"{case['case_id']}_{source_backbone.lower()}_s10"
                image_path = OUT / "snapshots" / f"{obs_id}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(image_path)
                offset = native_replan_offset(s10)
                if len(actions) < s10 + offset:
                    raise ValueError(f"Next native replan not observed in trace for {key}")
                rows.append({
                    **case, "observation_id": obs_id,
                    "source_backbone_path": source_backbone,
                    "source_environment_seed": int(episode["environment_seed"]),
                    "source_trace": trace.relative_to(ROOT).as_posix(),
                    "source_trace_sha256": sha256(trace),
                    "saved_action_prefix_replayed": s10,
                    "s10_confirmation_action_step": s10,
                    "s10_modulo_8": s10 % DISPATCH,
                    "s10_is_native_replan_boundary": s10 % DISPATCH == 0,
                    "native_replan_after_action_step": s10 + offset,
                    "next_native_query_before_action_step": s10 + offset + 1,
                    "actions_after_s10_until_native_replan": offset,
                    "s10_is_artificial_replan_query": s10 % DISPATCH != 0,
                    "reward_at_s10": reward_s10,
                    "donor_contact_at_s10": donor, "receiver_contact_at_s10": receiver,
                    "cube_table_contact_at_s10": table,
                    "receiver_gap_valid_at_s10": gap is not None,
                    "receiver_surface_gap_cm_at_s10": "" if gap is None else gap["clearance_cm"],
                    "receiver_distance_scalar_cm_at_s10": "" if gap is None else gap["distance_scalar_cm"],
                    "receiver_witness_segment_cm_at_s10": "" if gap is None else gap["witness_segment_cm"],
                    "nativeccd_enabled": not bool(int(distance_model.opt.disableflags)
                                                   & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)),
                    "image_path": image_path.relative_to(ROOT).as_posix(),
                    "model_input_image_sha256": hash_array(pixels),
                    "raw_frame_sha256": _observation_image_sha256(obs["pixels"]["top"]),
                    "raw_state_sha256": hash_array(state),
                    "raw_state": json.dumps(state.tolist(), separators=(",", ":")),
                })
                images.append(pixels)
                states.append(state)
                trace_paths.append(trace)
    finally:
        env.close()
    image_batch, state_batch = np.stack(images), np.stack(states)
    np.savez_compressed(OUT / "input_observations.npz",
                        observation_ids=np.asarray([r["observation_id"] for r in rows]),
                        images=image_batch, states=state_batch)
    return rows, image_batch, state_batch, trace_paths


def write_contact_sheet(rows: list[dict]) -> None:
    from PIL import Image, ImageDraw
    width, height, label_h = 320, 240, 46
    sheet = Image.new("RGB", (width * 3, (height + label_h) * 4), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        image = Image.open(ROOT / row["image_path"]).convert("RGB").resize((width, height))
        x, y = (i % 3) * width, (i // 3) * (height + label_h)
        sheet.paste(image, (x, y))
        title = f"S{row['training_seed']} {row['winner_direction']} {row['initial_state_id']}"
        gap = row["receiver_surface_gap_cm_at_s10"]
        gap_text = "gap not measured" if gap == "" else f"receiver clearance {float(gap):.1f} cm"
        draw.text((x + 4, y + height + 3), title, fill="black")
        draw.text((x + 4, y + height + 22), f"source path: {row['source_backbone_path']} · {gap_text}", fill="black")
    sheet.save(OUT / "s10_input_contact_sheet.png")


def capture_only() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = select_cases(read_csv(PAIR_CSV), read_csv(PATH_CSV))
    anchors = validate_anchor_files(choose_anchors())
    observations, _, _, traces = capture_inputs(cases)
    write_csv(OUT / "selected_cases.csv", cases)
    write_csv(OUT / "case_observations.csv", observations)
    write_csv(OUT / "anchor_choices.csv", anchors)
    write_contact_sheet(observations)
    lock = build_lock(cases, observations, anchors, traces)
    (OUT / "protocol_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"Captured {len(observations)} S10 inputs for {len(cases)} paired starts.")
    print(OUT / "protocol_lock.json")


def build_lock(cases, observations, anchors, traces) -> dict:
    overlay_root = Path(os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT",
                                     str(DEFAULT_HF_OVERLAY_ROOT))).resolve()
    inputs = [PAIR_CSV, PATH_CSV, EVENT_CSV, ANCHOR_CSV, ANCHOR_SUMMARY,
              Path(__file__).resolve(), ROOT / "scripts" / "analysis" / "run_aloha_equal_pickup_time.py",
              ROOT / "scripts" / "analysis" / "probe_aloha_matched_action_overlay.py",
              ROOT / "scripts" / "analysis" / "analyze_aloha_handover.py",
              ROOT / "scripts" / "analysis" / "analyze_aloha_equal_window_residuals.py",
              ROOT / "scripts" / "analysis" / "analyze_aloha_r4_failures.py",
              ROOT / "envs" / "aloha_env.py", ROOT / "data" / "aloha" / "dataset.py",
              ROOT / "models" / "vla.py", ROOT / "models" / "backbones.py",
              ROOT / "models" / "vision_patch_projection.py",
              ROOT / "models" / "vla_train.py", ROOT / "models" / "flow_matching.py",
              ROOT / "experiment_protocol.py", ROOT / "configs" / "registry.py",
              ROOT / "configs" / "base_config.py",
              ROOT / "configs" / "aloha" / "exp01_baseline.py",
              ROOT / "configs" / "aloha" / "exp05_groot_transfer.py",
              ROOT / "configs" / "aloha" / "exp06_qwen3vl_transfer.py",
              OUT / "input_observations.npz",
              OUT / "selected_cases.csv", OUT / "case_observations.csv",
              OUT / "s10_input_contact_sheet.png"]
    groot_weights = ROOT / "asset" / "models" / "groot_n17_3b"
    qwen_model = ROOT / "asset" / "models" / "qwen3_vl_2b"
    cosmos_processor = ROOT / "asset" / "models" / "cosmos_reason2_2b"
    inputs.extend(p for directory in (groot_weights, qwen_model) for p in directory.glob("*")
                  if p.is_file())
    inputs.extend(cosmos_processor / name for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.json",
        "preprocessor_config.json", "video_preprocessor_config.json", "merges.txt",
        "vocab.json", "generation_config.json") if (cosmos_processor / name).is_file())
    for name in ("transformers", "huggingface_hub"):
        package_root = overlay_root / name
        if not package_root.is_dir():
            raise FileNotFoundError(f"Existing overlay source missing: {package_root}")
        inputs.extend(p for p in package_root.rglob("*") if p.is_file()
                      and p.suffix.lower() in {".py", ".json", ".txt"})
    inputs.extend((OUT / "snapshots").glob("*.png"))
    inputs.extend(traces)
    inputs.extend(ROOT / a["checkpoint_path"] for a in anchors)
    inputs.extend(ROOT / a["result_path"] for a in anchors)
    hashes = {lock_path_label(p): sha256(p.resolve()) for p in sorted(set(inputs))}
    return {
        "schema": 1,
        "purpose": "exploratory prediction query; no predicted action is executed",
        "study_id": STUDY, "plan_id": PLAN,
        "selection_rule": "lowest initial_state_id per training seed and fixed-window winner direction among prefix-verified pairs with winner R4 visible in the common saved horizon",
        "model_assets": {
            "groot_weights": "asset/models/groot_n17_3b",
            "groot_processor": "asset/models/cosmos_reason2_2b",
            "qwen_weights_and_processor": "asset/models/qwen3_vl_2b",
        },
        "transformers_overlay": {
            "source_root": overlay_root.as_posix(),
            "transformers_version": "4.57.6",
            "huggingface_hub_version": "0.36.0",
            "torch_version": "2.10.0",
        },
        "selected_cases": cases,
        "observation_count": len(observations),
        "observations": [{k: row[k] for k in (
            "observation_id", "training_seed", "initial_state_id", "winner_direction",
            "source_backbone_path", "s10_confirmation_action_step", "s10_is_native_replan_boundary",
            "native_replan_after_action_step", "next_native_query_before_action_step",
            "actions_after_s10_until_native_replan",
            "donor_contact_at_s10", "receiver_contact_at_s10", "cube_table_contact_at_s10",
            "receiver_gap_valid_at_s10", "receiver_surface_gap_cm_at_s10",
            "model_input_image_sha256", "raw_state_sha256", "image_path")}
            for row in observations],
        "anchors": anchors,
        "inference": {
            "backbone_read": "layer 16 through production VLAModel.encode_vlm",
            "instruction": TASK_TEXT,
            "same_input": "same model-input image bytes and raw 14-D joint state across both heads",
            "noise": "one explicitly materialized Gaussian tensor per observation reused bitwise across all backbones and anchors; single draw is exploratory",
            "chunk_steps": CHUNK, "configured_replan_prefix_steps": DISPATCH,
            "remaining_chunk_steps_not_dispatched": CHUNK - DISPATCH,
            "predicted_action_stepping": False,
            "s10_query": "S10 queried as a fresh head call; native 8-step replan status logged for every path",
            "primary_checkpoint": "fixed epoch 250, same epoch across all six trained heads",
            "anchor_sensitivity": "epoch 25 minimum saved-anchor validation loss versus per-head best development-probe epoch; not selected on final-test data",
        },
        "inputs_sha256": hashes, "script_sha256": sha256(Path(__file__).resolve()),
    }


def feature_metrics(left: np.ndarray, right: np.ndarray) -> dict:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "cosine": float(np.dot(a, b) / max(na * nb, 1e-12)),
        "mean_abs": float(np.mean(np.abs(a - b))),
        "relative_l2": float(np.linalg.norm(a - b) / max((na + nb) / 2, 1e-12)),
    }


def target_gap_by_group(left: np.ndarray, right: np.ndarray) -> dict:
    """Separate radian joint coordinates from configured gripper units."""
    gap = np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))
    if gap.shape[-1] != 14:
        raise ValueError(f"Expected 14 ALOHA target dimensions, got {gap.shape[-1]}")
    joint_dims = list(range(6)) + list(range(7, 13))
    gripper_dims = [6, 13]
    return {
        "arm_joint_radians": float(np.mean(gap[..., joint_dims])),
        "gripper_configured_units": float(np.mean(gap[..., gripper_dims])),
        "arithmetic_all_dimensions": float(np.mean(gap)),
    }


MATCHED_HEAD_CONFIG_FIELDS = (
    "action_dim", "state_dim", "action_horizon", "inference_horizon", "num_flow_steps",
    "vlm_hidden_size", "vlm_adapter_dim", "lora_rank", "lora_scale", "pos_enc_dim",
    "readout_heads", "adapter_dropout", "use_dit_decoder", "dit_hidden_dim",
    "dit_num_layers", "dit_num_heads", "decoder_hidden_dim", "decoder_num_layers",
    "decoder_dropout", "fusion_mode", "use_relative_actions", "canonicalize_padding",
    "vlm_bf16_reduced_precision_reduction", "state_mean", "state_std", "action_mean",
    "action_std", "vlm_extract_layers", "img_seq_len", "img_grid_h", "img_grid_w",
    "aloha_img_h", "aloha_img_w", "camera_key", "task_text",
)


def head_inference_signature(cfg) -> dict:
    values = {}
    for field in MATCHED_HEAD_CONFIG_FIELDS:
        value = getattr(cfg, field)
        values[field] = list(value) if isinstance(value, (tuple, list)) else value
    values["n_vlm_layers"] = getattr(cfg, "n_vlm_layers", None)
    values["n_views"] = getattr(cfg, "n_views", 1)
    return values


def assert_matched_head_configs(configs: dict[tuple[str, int, str], object]) -> dict:
    """Fail closed if any saved head would receive different state/action scales."""
    if len(configs) != 18:
        raise ValueError(f"Expected all 18 checkpoint configs, got {len(configs)}")
    signatures = {key: head_inference_signature(cfg) for key, cfg in configs.items()}
    reference = next(iter(signatures.values()))
    for key, signature in signatures.items():
        if signature != reference:
            differing = [field for field in reference if signature[field] != reference[field]]
            raise ValueError(f"Checkpoint inference settings differ for {key}: {differing}")
    return reference


def explicit_sample(decoder, cond, adapted, initial_noise, num_steps: int):
    """Same Euler flow integration as DiTFlowDecoder.sample, with locked noise."""
    x = initial_noise.clone()
    dt = 1.0 / num_steps
    for step in range(num_steps):
        t = torch.full((x.shape[0],), step / num_steps, device=x.device, dtype=x.dtype)
        x = x + decoder.forward(x, t, cond, adapted) * dt
    return x


def make_noise(seed: int, shape: tuple[int, ...], device, dtype):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.randn(shape, device=device, dtype=dtype)


def assert_native_sampler_parity(decoder, cond, adapted, noise, noise_seed: int,
                                 num_steps: int) -> None:
    """Verify explicit-noise integration matches the production sampler once."""
    observed = {}
    original_forward = decoder.forward

    def capture_first(x, t, condition, tokens):
        if "noise" not in observed:
            observed["noise"] = x.detach().clone()
        return original_forward(x, t, condition, tokens)

    decoder.forward = capture_first
    torch.manual_seed(noise_seed)
    torch.cuda.manual_seed_all(noise_seed)
    try:
        native = decoder.sample(cond, num_steps, adapted)
    finally:
        decoder.forward = original_forward
    if "noise" not in observed or not torch.equal(observed["noise"], noise):
        raise ValueError("Explicit noise does not match the production sampler's initial draw")
    with torch.inference_mode():
        explicit = explicit_sample(decoder, cond, adapted, noise, num_steps)
    if not torch.allclose(native, explicit, atol=1e-7, rtol=0):
        raise ValueError("Explicit-noise Euler output differs from the native sampler")


def run_inference() -> None:
    global torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("This prediction probe requires an available CUDA GPU.")
    device = torch.device("cuda")
    lock_path = OUT / "protocol_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Run --capture-only and review its lock before inference.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    overlay = lock["transformers_overlay"]
    live_overlay_root = Path(os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT", "")).resolve()
    if live_overlay_root.as_posix() != overlay["source_root"]:
        raise RuntimeError("Use probe_aloha_matched_action_overlay.py with the locked package root.")
    import transformers
    import huggingface_hub
    if (transformers.__version__ != overlay["transformers_version"]
            or huggingface_hub.__version__ != overlay["huggingface_hub_version"]
            or torch.__version__ != overlay["torch_version"]):
        raise RuntimeError("Runtime versions differ from the locked Transformers/Hub/Torch stack.")
    if lock["script_sha256"] != sha256(Path(__file__).resolve()):
        raise ValueError("Probe script changed after capture; regenerate the protocol lock.")
    for relpath, expected in lock["inputs_sha256"].items():
        path = Path(relpath.removeprefix("external:")) if relpath.startswith("external:") else ROOT / relpath
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Locked input changed: {relpath}")

    from PIL import Image
    from configs.registry import get_config
    from experiment_protocol import checkpoint_config
    from models.vla import VLAModel
    from models.vla_train import VLATrainModel

    observation_rows = read_csv(OUT / "case_observations.csv")
    input_archive = np.load(OUT / "input_observations.npz", allow_pickle=False)
    ids = [str(x) for x in input_archive["observation_ids"]]
    if len(ids) != 12 or len(observation_rows) != 12 or set(ids) != {
            r["observation_id"] for r in observation_rows}:
        raise ValueError("Locked 12-observation cohort is incomplete or changed")
    images = {oid: image for oid, image in zip(ids, input_archive["images"])}
    raw_states = {oid: state for oid, state in zip(ids, input_archive["states"])}
    from PIL import Image
    for row in observation_rows:
        oid = row["observation_id"]
        if (hash_array(images[oid]) != row["model_input_image_sha256"]
                or hash_array(raw_states[oid]) != row["raw_state_sha256"]):
            raise ValueError(f"Saved observation tensor hash mismatch for {oid}")
        saved_png = np.asarray(Image.open(ROOT / row["image_path"]).convert("RGB"), dtype=np.uint8)
        if not np.array_equal(saved_png, images[oid]):
            raise ValueError(f"Saved PNG differs from model-input image tensor for {oid}")

    anchors = validate_anchor_files(choose_anchors())
    anchors_by_key = {}
    for anchor in anchors:
        anchors_by_key.setdefault((anchor["backbone"], int(anchor["training_seed"])), {})[
            anchor["anchor_role"]] = anchor

    checkpoint_configs = {}
    encoder_provenance_by_backbone = {}
    live_encoder_verified = set()
    for anchor in anchors:
        backbone = anchor["backbone"]
        exp = MODELS[backbone][0]
        checkpoint = torch.load(ROOT / anchor["checkpoint_path"],
                                map_location="cpu", weights_only=False)
        cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                verify_live_encoder=False)
        provenance = checkpoint.get("encoder_provenance", {})
        encoder_provenance = (provenance.get("encoder_code_id"),
                              provenance.get("source_assets"))
        if (backbone in encoder_provenance_by_backbone
                and encoder_provenance_by_backbone[backbone] != encoder_provenance):
            raise ValueError(f"Frozen encoder provenance differs across {backbone} checkpoints")
        encoder_provenance_by_backbone[backbone] = encoder_provenance
        if backbone not in live_encoder_verified:
            # Hash the multi-GB frozen weights once per backbone, then confirm
            # every checkpoint was trained against the same recorded assets.
            cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                    verify_live_encoder=True)
            live_encoder_verified.add(backbone)
        checkpoint_configs[(backbone, int(anchor["training_seed"]), anchor["anchor_role"])] = cfg
    matched_config = assert_matched_head_configs(checkpoint_configs)

    configs, features, input_metadata = {}, {}, {}
    raw_arrays, feature_rows = {}, []
    # Frozen backbone VLMs are loaded once each. Their layer-16 outputs are
    # reused for all checkpoint anchors because the backbone itself is frozen.
    shared_instruction = None
    for backbone, (exp, _) in MODELS.items():
        cfg = checkpoint_configs[(backbone, SEEDS[0], "min_validation_loss")]
        if cfg.task_text != TASK_TEXT or (shared_instruction is not None
                                          and cfg.task_text != shared_instruction):
            raise ValueError(f"Unexpected/different instruction for {backbone}: {cfg.task_text}")
        shared_instruction = cfg.task_text
        cfg.device = "cuda"
        model = VLAModel(cfg)
        model.vlm.to(device).eval()
        configs[backbone] = cfg
        for row in observation_rows:
            oid = row["observation_id"]
            image = Image.fromarray(images[oid], mode="RGB")
            inputs = model.build_vlm_inputs([image], [cfg.task_text], device)
            ids_np = inputs["input_ids"].detach().cpu().numpy()[0]
            attn = inputs.get("attention_mask")
            valid = (np.ones_like(ids_np, dtype=bool) if attn is None else
                     attn.detach().cpu().numpy()[0].astype(bool))
            grid = inputs.get("image_grid_thw")
            grid_values = ([] if grid is None else
                           grid.detach().cpu().numpy().reshape(-1).tolist())
            ids_saved = inputs["input_ids"].detach().cpu().clone()
            attn_saved = None if attn is None else attn.detach().cpu().clone()
            tokens, image_mask = model.encode_vlm(inputs)
            tokens_cpu = tokens.detach().float().cpu()
            image_mask_cpu = image_mask.detach().cpu()
            mask = image_mask_cpu.numpy()[0].astype(bool)
            valid_mask = np.zeros_like(mask, dtype=bool)
            valid_mask[:len(valid)] = valid
            text_mask = valid_mask & ~mask
            features[(oid, backbone)] = {
                "tokens": tokens_cpu, "image_mask": image_mask_cpu,
                "image_indices": np.flatnonzero(mask),
                "text_indices": np.flatnonzero(text_mask),
                "grid_thw": grid_values, "input_ids": ids_saved,
                "attention_mask": attn_saved,
            }
            input_metadata[(oid, backbone)] = {
                "input_ids_sha256": hash_array(ids_np),
                "attention_mask_sha256": hash_array(valid.astype(np.uint8)),
                "raw_image_token_count": int(mask.sum()),
                "valid_nonimage_token_count": int(text_mask.sum()),
                "sequence_tokens_before_model_pad": int(len(valid)),
                "image_grid_thw": json.dumps(grid_values),
            }
        del model
        torch.cuda.empty_cache()

    # Compare raw frozen layer-16 feature vectors on exactly the same pixels.
    for row in observation_rows:
        oid = row["observation_id"]
        groot, qwen = features[(oid, "GR00T")], features[(oid, "Qwen")]
        g_tokens, q_tokens = groot["tokens"][0].numpy(), qwen["tokens"][0].numpy()
        g_img, q_img = g_tokens[groot["image_indices"]], q_tokens[qwen["image_indices"]]
        g_txt, q_txt = g_tokens[groot["text_indices"]], q_tokens[qwen["text_indices"]]
        same_grid = groot["grid_thw"] == qwen["grid_thw"] and g_img.shape == q_img.shape
        if g_tokens.shape[-1] != q_tokens.shape[-1] or not len(g_txt) or not len(q_txt):
            raise ValueError(f"Unexpected raw feature shape/tokenization for {oid}")
        img_metric = feature_metrics(g_img, q_img) if same_grid else feature_metrics(g_img.mean(0), q_img.mean(0))
        text_metric = feature_metrics(g_txt.mean(0), q_txt.mean(0))
        feature_rows.append({
            **{k: row[k] for k in ("observation_id", "case_id", "training_seed",
                                    "initial_state_id", "winner_direction",
                                    "source_backbone_path", "model_input_image_sha256",
                                    "raw_state_sha256")},
            "groot_image_token_count": len(g_img), "qwen_image_token_count": len(q_img),
            "groot_valid_nonimage_tokens": len(g_txt), "qwen_valid_nonimage_tokens": len(q_txt),
            "image_grid_match": same_grid,
            "image_vectors_comparison": ("same-grid patch-index sequence" if same_grid
                                         else "pooled image-token mean; grids differ"),
            "raw_image_cosine": img_metric["cosine"],
            "raw_image_mean_abs": img_metric["mean_abs"],
            "raw_image_relative_l2": img_metric["relative_l2"],
            "raw_nonimage_mean_cosine": text_metric["cosine"],
            "raw_nonimage_mean_abs": text_metric["mean_abs"],
            "raw_nonimage_relative_l2": text_metric["relative_l2"],
            "input_ids_equal": bool(np.array_equal(groot["input_ids"].numpy(), qwen["input_ids"].numpy())),
            "groot_input_ids_sha256": input_metadata[(oid, "GR00T")]["input_ids_sha256"],
            "qwen_input_ids_sha256": input_metadata[(oid, "Qwen")]["input_ids_sha256"],
            "groot_attention_mask_sha256": input_metadata[(oid, "GR00T")]["attention_mask_sha256"],
            "qwen_attention_mask_sha256": input_metadata[(oid, "Qwen")]["attention_mask_sha256"],
            "groot_image_grid_thw": input_metadata[(oid, "GR00T")]["image_grid_thw"],
            "qwen_image_grid_thw": input_metadata[(oid, "Qwen")]["image_grid_thw"],
            "groot_raw_feature_sha256": hash_array(g_tokens),
            "qwen_raw_feature_sha256": hash_array(q_tokens),
            "same_image_bytes": True, "same_raw_state": True,
        })
        for backbone, item in (("GR00T", groot), ("Qwen", qwen)):
            raw_arrays[f"tokens_{oid}_{backbone}"] = item["tokens"].numpy()
            raw_arrays[f"image_mask_{oid}_{backbone}"] = item["image_mask"].numpy()
            raw_arrays[f"image_indices_{oid}_{backbone}"] = item["image_indices"]
            raw_arrays[f"text_indices_{oid}_{backbone}"] = item["text_indices"]
            raw_arrays[f"input_ids_{oid}_{backbone}"] = item["input_ids"].numpy()
            if item["attention_mask"] is not None:
                raw_arrays[f"attention_mask_{oid}_{backbone}"] = item["attention_mask"].numpy()
    np.savez_compressed(OUT / "raw_backbone_vectors.npz", **raw_arrays)
    write_csv(OUT / "raw_feature_comparison.csv", feature_rows)

    prediction_arrays, prediction_rows = {}, []
    sampler_checked = False
    for backbone, (exp, _) in MODELS.items():
        cfg = configs[backbone]
        train_model = VLATrainModel(cfg).to(device).eval()
        for seed in SEEDS:
            for role in ANCHOR_ROLES:
                anchor = anchors_by_key[(backbone, seed)][role]
                checkpoint = torch.load(ROOT / anchor["checkpoint_path"],
                                        map_location="cpu", weights_only=False)
                train_model.load_state_dict(checkpoint["state_dict"], strict=True)
                train_model.eval()
                for row in observation_rows:
                    if int(row["training_seed"]) != seed:
                        continue
                    oid = row["observation_id"]
                    feature = features[(oid, backbone)]
                    embed = feature["tokens"].to(device)
                    image_mask = feature["image_mask"].to(device)
                    raw_state = raw_states[oid]
                    state_mean = np.asarray(cfg.state_mean, dtype=np.float32)
                    state_std = np.asarray(cfg.state_std, dtype=np.float32)
                    normalized_state = ((raw_state - state_mean) / (state_std + 1e-8)).astype(np.float32)
                    state_normalization_sha = hash_array(np.asarray(
                        [cfg.state_mean, cfg.state_std], dtype=np.float64))
                    action_denormalization_sha = hash_array(np.asarray(
                        [cfg.action_mean, cfg.action_std], dtype=np.float64))
                    state_t = torch.from_numpy(normalized_state).unsqueeze(0).to(device)
                    with torch.inference_mode():
                        cond, adapted = train_model._build_cond(embed, state_t, image_mask)
                    noise_seed = (NOISE_SEED_BASE + seed * 100_000
                                  + int(row["initial_state_id"]) * 10
                                  + (0 if row["source_backbone_path"] == "GR00T" else 1))
                    noise = make_noise(noise_seed, (1, CHUNK, cfg.action_dim), device, cond.dtype)
                    if not sampler_checked:
                        assert_native_sampler_parity(train_model.decoder, cond, adapted, noise,
                                                     noise_seed, cfg.num_flow_steps)
                        sampler_checked = True
                    with torch.inference_mode():
                        normalized_tensor = explicit_sample(train_model.decoder, cond, adapted,
                                                            noise, cfg.num_flow_steps)
                    normalized = normalized_tensor[0].detach().float().cpu().numpy()
                    mean = np.asarray(cfg.action_mean, dtype=np.float32)
                    std = np.asarray(cfg.action_std, dtype=np.float32)
                    target = normalized * std + mean
                    name = f"{oid}_{backbone}_s{seed}_{role}"
                    noise_cpu = noise[0].detach().float().cpu().numpy()
                    context = cond[0, :cfg.vlm_adapter_dim].detach().float().cpu().numpy()
                    condition = cond[0].detach().float().cpu().numpy()
                    adapted_np = adapted[0].detach().float().cpu().numpy()
                    prediction_arrays.setdefault(f"noise_{oid}", noise_cpu)
                    if not np.array_equal(prediction_arrays[f"noise_{oid}"], noise_cpu):
                        raise ValueError(f"Common noise differs across models/anchors for {oid}")
                    prediction_arrays[f"normalized_{name}"] = normalized
                    prediction_arrays[f"target_{name}"] = target
                    prediction_arrays[f"adapted_tokens_{name}"] = adapted_np
                    prediction_arrays[f"context_{name}"] = context
                    prediction_arrays[f"condition_{name}"] = condition
                    prediction_arrays[f"normalized_state_{name}"] = normalized_state
                    prediction_rows.append({
                        "observation_id": oid, "case_id": row["case_id"],
                        "training_seed": seed, "initial_state_id": row["initial_state_id"],
                        "winner_direction": row["winner_direction"],
                        "source_backbone_path": row["source_backbone_path"],
                        "backbone": backbone, "anchor_role": role,
                        "checkpoint_epoch": anchor["checkpoint_epoch"],
                        "checkpoint_sha256": anchor["checkpoint_sha256"],
                        "noise_seed": noise_seed, "noise_tensor_sha256": hash_array(noise_cpu),
                        "input_image_sha256": row["model_input_image_sha256"],
                        "input_state_sha256": hash_array(raw_state),
                        "input_normalized_state_sha256": hash_array(normalized_state),
                        "state_normalization_sha256": state_normalization_sha,
                        "action_denormalization_sha256": action_denormalization_sha,
                        "raw_layer16_feature_sha256": hash_array(feature["tokens"][0].numpy()),
                        "adapted_token_sha256": hash_array(adapted_np),
                        "context_sha256": hash_array(context),
                        "combined_condition_sha256": hash_array(condition),
                        "normalized_chunk_sha256": hash_array(normalized),
                        "de_normalized_target_chunk_sha256": hash_array(target),
                        "context_vector_l2": float(np.linalg.norm(context)),
                        "normalized_state_l2": float(np.linalg.norm(normalized_state)),
                        "combined_condition_l2": float(np.linalg.norm(cond[0].detach().float().cpu().numpy())),
                        "full_predicted_chunk_steps": CHUNK,
                        "configured_dispatch_prefix_steps": DISPATCH,
                        "remaining_undispatched_chunk_steps": CHUNK - DISPATCH,
                        "first8_normalized_mean_abs": float(np.mean(np.abs(normalized[:DISPATCH]))),
                        "first8_target_mean_abs_native_units": float(np.mean(np.abs(target[:DISPATCH]))),
                        "first8_target_mean_abs_by_dimension": json.dumps(
                            np.mean(np.abs(target[:DISPATCH]), axis=0).tolist()),
                        "action_coordinates": "arm joint targets use radians; dimensions 6 and 13 are configured gripper target units",
                        "s10_is_native_replan_boundary": row["s10_is_native_replan_boundary"],
                        "fresh_prediction_executed": False,
                    })
        del train_model
        torch.cuda.empty_cache()

    np.savez_compressed(OUT / "prediction_vectors.npz", **prediction_arrays)
    write_csv(OUT / "prediction_records.csv", prediction_rows)
    comparisons, drifts = compare_predictions(prediction_rows, prediction_arrays, feature_rows,
                                              observation_rows, anchors)
    write_csv(OUT / "directional_candidate_summary.csv", summarize_directional_candidates())
    write_csv(OUT / "paired_action_comparisons.csv", comparisons)
    write_csv(OUT / "same_backbone_anchor_sensitivity.csv", drifts)
    write_plots(feature_rows, comparisons, drifts, prediction_arrays)
    write_report(feature_rows, comparisons, drifts, observation_rows, anchors)
    manifest = build_manifest(lock, feature_rows, prediction_rows, comparisons, drifts)
    manifest["matched_inference_config"] = matched_config
    manifest["pretrained_asset_paths"] = [path for path in lock["inputs_sha256"]
                                          if path.startswith("asset/models/")]
    manifest["model_assets"] = lock["model_assets"]
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"GPU probe complete: {len(prediction_rows)} head/input/anchor rows, "
          f"{len(comparisons)} cross-backbone action comparisons.")


def compare_predictions(prediction_rows, arrays, feature_rows, observation_rows, anchors):
    by_prediction = {(r["observation_id"], r["backbone"], r["anchor_role"]): r
                     for r in prediction_rows}
    by_feature = {r["observation_id"]: r for r in feature_rows}
    comparisons, drift = [], []
    for observation in observation_rows:
        oid, seed = observation["observation_id"], int(observation["training_seed"])
        for role in ANCHOR_ROLES:
            groot = by_prediction[(oid, "GR00T", role)]
            qwen = by_prediction[(oid, "Qwen", role)]
            gkey = f"{oid}_GR00T_s{seed}_{role}"
            qkey = f"{oid}_Qwen_s{seed}_{role}"
            gn = arrays[f"normalized_{gkey}"]
            qn = arrays[f"normalized_{qkey}"]
            gt = arrays[f"target_{gkey}"]
            qt = arrays[f"target_{qkey}"]
            normalized_prefix = feature_metrics(gn[:DISPATCH], qn[:DISPATCH])
            target_by_dim = np.mean(np.abs(gt[:DISPATCH] - qt[:DISPATCH]), axis=0)
            target_gap_groups = target_gap_by_group(gt[:DISPATCH], qt[:DISPATCH])
            g_adapted = arrays[f"adapted_tokens_{gkey}"]
            q_adapted = arrays[f"adapted_tokens_{qkey}"]
            g_context = arrays[f"context_{gkey}"]
            q_context = arrays[f"context_{qkey}"]
            g_condition = arrays[f"condition_{gkey}"]
            q_condition = arrays[f"condition_{qkey}"]
            condition_metrics = feature_metrics(g_condition, q_condition)
            comparisons.append({
                "observation_id": oid, "case_id": observation["case_id"],
                "training_seed": seed, "initial_state_id": observation["initial_state_id"],
                "winner_direction": observation["winner_direction"],
                "source_backbone_path": observation["source_backbone_path"],
                "anchor_role": role,
                "groot_epoch": groot["checkpoint_epoch"], "qwen_epoch": qwen["checkpoint_epoch"],
                "raw_image_feature_cosine": by_feature[oid]["raw_image_cosine"],
                "adapted_token_cosine": feature_metrics(g_adapted, q_adapted)["cosine"],
                "adapter_context_cosine": feature_metrics(g_context, q_context)["cosine"],
                "combined_condition_cosine": condition_metrics["cosine"],
                "combined_condition_mean_abs_difference": condition_metrics["mean_abs"],
                "combined_condition_relative_l2_difference": condition_metrics["relative_l2"],
                "same_image_hash": groot["input_image_sha256"] == qwen["input_image_sha256"],
                "same_state_hash": groot["input_state_sha256"] == qwen["input_state_sha256"],
                "same_normalized_state": groot["input_normalized_state_sha256"] ==
                    qwen["input_normalized_state_sha256"],
                "same_state_normalization": groot["state_normalization_sha256"] ==
                    qwen["state_normalization_sha256"],
                "same_action_denormalization": groot["action_denormalization_sha256"] ==
                    qwen["action_denormalization_sha256"],
                "same_noise_tensor": groot["noise_tensor_sha256"] == qwen["noise_tensor_sha256"],
                "noise_tensor_sha256": groot["noise_tensor_sha256"],
                "normalized_prefix_mean_abs_difference": normalized_prefix["mean_abs"],
                "normalized_prefix_relative_l2_difference": normalized_prefix["relative_l2"],
                "target_prefix_mean_abs_difference_arm_joints_radians": target_gap_groups[
                    "arm_joint_radians"],
                "target_prefix_mean_abs_difference_grippers_configured_units": target_gap_groups[
                    "gripper_configured_units"],
                "target_prefix_mean_abs_difference_arithmetic_all_dimensions": target_gap_groups[
                    "arithmetic_all_dimensions"],
                "target_prefix_mean_abs_difference_by_dimension": json.dumps(target_by_dim.tolist()),
                "target_full_chunk_mean_abs_difference_arithmetic_all_dimensions": float(
                    np.mean(np.abs(gt - qt))),
                "target_undispatched_suffix_mean_abs_difference_arithmetic_all_dimensions": float(
                    np.mean(np.abs(gt[DISPATCH:] - qt[DISPATCH:]))),
                "predicted_actions_executed": False,
            })

            # The fixed-epoch comparison is primary; best-dev/min-loss and
            # min-loss/epoch-250 are separate within-head checkpoint sensitivities.
            if role == "fixed_epoch250":
                for step in range(DISPATCH):
                    for dim in range(gt.shape[1]):
                        delta = float(qt[step, dim] - gt[step, dim])
                        directional_records.append({
                            "observation_id": oid, "case_id": observation["case_id"],
                            "training_seed": seed,
                            "winner_direction": observation["winner_direction"],
                            "source_backbone_path": observation["source_backbone_path"],
                            "dispatch_action_index_1based": step + 1,
                            "action_dimension": dim,
                            "qwen_minus_groot_target": delta,
                        })
        for model in ("GR00T", "Qwen"):
            for later_role in ("best_dev_probe", "fixed_epoch250"):
                early = by_prediction[(oid, model, "min_validation_loss")]
                later = by_prediction[(oid, model, later_role)]
                early_key = f"{oid}_{model}_s{seed}_min_validation_loss"
                later_key = f"{oid}_{model}_s{seed}_{later_role}"
                early_n = arrays[f"normalized_{early_key}"][:DISPATCH]
                later_n = arrays[f"normalized_{later_key}"][:DISPATCH]
                early_t = arrays[f"target_{early_key}"][:DISPATCH]
                later_t = arrays[f"target_{later_key}"][:DISPATCH]
                checkpoint_gap_groups = target_gap_by_group(early_t, later_t)
                drift.append({
                    "observation_id": oid, "case_id": observation["case_id"],
                    "training_seed": seed, "initial_state_id": observation["initial_state_id"],
                    "winner_direction": observation["winner_direction"],
                    "source_backbone_path": observation["source_backbone_path"],
                    "backbone": model, "comparison": f"epoch25_to_{later_role}",
                    "min_loss_epoch": early["checkpoint_epoch"],
                    "later_anchor_epoch": later["checkpoint_epoch"],
                    "normalized_prefix_mean_abs_checkpoint_drift": float(np.mean(
                        np.abs(early_n - later_n))),
                    "target_prefix_mean_abs_checkpoint_drift_arm_joints_radians": checkpoint_gap_groups[
                        "arm_joint_radians"],
                    "target_prefix_mean_abs_checkpoint_drift_grippers_configured_units": checkpoint_gap_groups[
                        "gripper_configured_units"],
                    "target_prefix_mean_abs_checkpoint_drift_arithmetic_all_dimensions": checkpoint_gap_groups[
                        "arithmetic_all_dimensions"],
                    "target_prefix_mean_abs_checkpoint_drift_by_dimension": json.dumps(
                        np.mean(np.abs(early_t - later_t), axis=0).tolist()),
                    "same_initial_noise": early["noise_tensor_sha256"] == later["noise_tensor_sha256"],
                    "development_success_at_min_loss": next(a["development_success"] for a in anchors
                        if a["backbone"] == model and int(a["training_seed"]) == seed
                        and a["anchor_role"] == "min_validation_loss"),
                    "development_success_at_later_anchor": next(a["development_success"] for a in anchors
                        if a["backbone"] == model and int(a["training_seed"]) == seed
                        and a["anchor_role"] == later_role),
                })
    return comparisons, drift


directional_records: list[dict] = []


def summarize_directional_candidates(records=None) -> list[dict]:
    """Screen repeatability across the three training seed pairs, not path votes."""
    result = []
    records = directional_records if records is None else records
    if not records:
        return result
    for step in range(1, DISPATCH + 1):
        for dim in range(14):
            group_stats = {}
            for direction in ("GR00T only", "Qwen only"):
                rows = [r for r in records
                        if r["winner_direction"] == direction
                        and r["dispatch_action_index_1based"] == step
                        and r["action_dimension"] == dim]
                by_pair = {}
                for row in rows:
                    by_pair.setdefault((int(row["training_seed"]), row["case_id"]), []).append(
                        float(row["qwen_minus_groot_target"]))
                seed_deltas = {}
                for (seed, _case_id), values in by_pair.items():
                    if seed in seed_deltas:
                        raise ValueError(f"More than one selected reset for seed/direction: {seed}/{direction}")
                    seed_deltas[seed] = float(np.median(values))
                vals = list(seed_deltas.values())
                median = float(np.median(vals)) if vals else 0.0
                group_stats[direction] = {
                    "n": len(vals), "median": median, "by_seed": seed_deltas,
                    "positive_n": sum(v > 0 for v in vals),
                    "negative_n": sum(v < 0 for v in vals),
                    "zero_n": sum(v == 0 for v in vals),
                }
            g, q = group_stats["GR00T only"], group_stats["Qwen only"]
            n_g, n_q = g["n"], q["n"]
            opposite_stable = (
                n_g == 3 and n_q == 3
                and max(g["positive_n"], g["negative_n"]) == 3
                and max(q["positive_n"], q["negative_n"]) == 3
                and (g["median"] > 0 > q["median"] or q["median"] > 0 > g["median"])
            )
            result.append({
                "dispatch_action_index_1based": step, "action_dimension": dim,
                "groot_only_seed_pair_n": n_g,
                "groot_only_qwen_minus_groot_median_by_seed_pair": g["median"],
                "groot_only_positive_seed_pairs": g["positive_n"],
                "groot_only_negative_seed_pairs": g["negative_n"],
                "groot_only_seed_pair_deltas": json.dumps(g["by_seed"], sort_keys=True),
                "qwen_only_seed_pair_n": n_q,
                "qwen_only_qwen_minus_groot_median_by_seed_pair": q["median"],
                "qwen_only_positive_seed_pairs": q["positive_n"],
                "qwen_only_negative_seed_pairs": q["negative_n"],
                "qwen_only_seed_pair_deltas": json.dumps(q["by_seed"], sort_keys=True),
                "opposite_stable_direction_candidate": opposite_stable,
            })
    return result


def write_plots(feature_rows, comparisons, drifts, arrays) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"S{r['training_seed']} {'G' if r['winner_direction']=='GR00T only' else 'Q'}-win "
              f"{r['initial_state_id']}/{r['source_backbone_path'][0]}" for r in feature_rows]
    colors = ["#2878a8" if r["winner_direction"] == "GR00T only" else "#d17b2e"
              for r in feature_rows]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, key, title in (
        (axes[0], "raw_image_cosine", "Layer-16 image-token cosine"),
        (axes[1], "raw_image_relative_l2", "Layer-16 image-token relative L2"),
    ):
        values = [float(r[key]) for r in feature_rows]
        ax.barh(y, values, color=colors, alpha=0.9)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-1, 1)
    axes[0].set_xlabel("Cosine similarity")
    axes[1].set_xlabel("Relative L2 distance")
    fig.suptitle("Frozen layer-16 features on the same S10 image/state input")
    fig.text(0.5, 0.01, "Outcome-conditioned reset starts; color shows which policy won the fixed-window start.",
             ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "raw_layer16_feature_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fixed = [r for r in comparisons if r["anchor_role"] == "fixed_epoch250"]
    heat = []
    for row in feature_rows:
        oid, seed = row["observation_id"], int(row["training_seed"])
        g = arrays[f"target_{oid}_GR00T_s{seed}_fixed_epoch250"]
        q = arrays[f"target_{oid}_Qwen_s{seed}_fixed_epoch250"]
        heat.append(np.mean(np.abs(g[:DISPATCH] - q[:DISPATCH]), axis=0))
    fig, ax = plt.subplots(figsize=(12, 6.3))
    im = ax.imshow(np.asarray(heat), aspect="auto", cmap="magma")
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    ax.set_xticks(np.arange(14), [f"d{i}" for i in range(14)])
    ax.set_xlabel("Action dimension (d6 and d13 are gripper target coordinates)")
    ax.set_title("Fixed epoch-250 heads: mean absolute target gap by dimension\n"
                 "first 8 predicted commands only; no predicted command was executed")
    fig.colorbar(im, ax=ax, label="Target gap in each dimension's configured units")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "action_target_difference_epoch250.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    comparisons = ("epoch25_to_best_dev_probe", "epoch25_to_fixed_epoch250")
    models = ("GR00T", "Qwen")
    metrics = (
        ("target_prefix_mean_abs_checkpoint_drift_arm_joints_radians",
         "Arm joint target gap (radians)"),
        ("target_prefix_mean_abs_checkpoint_drift_grippers_configured_units",
         "Gripper target gap (configured units)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    x = np.arange(2)
    width = 0.34
    for ax, (metric, ylabel) in zip(axes, metrics):
        for j, comp in enumerate(comparisons):
            med = [float(np.median([r[metric] for r in drifts
                                    if r["backbone"] == model and r["comparison"] == comp]))
                   for model in models]
            ax.bar(x + (j - 0.5) * width, med, width,
                   label=comp.replace("epoch25_to_", "epoch25 → "),
                   color=("#2878a8", "#d17b2e")[j])
        ax.set_xticks(x, models)
        ax.set_ylabel(ylabel)
        ax.set_title("Within-head checkpoint change")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "same_backbone_anchor_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_manifest(lock, feature_rows, prediction_rows, comparisons, drifts) -> dict:
    import torch
    import transformers
    import huggingface_hub
    import mujoco
    outputs = {p.relative_to(ROOT).as_posix(): sha256(p)
               for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    return {
        "schema": 1, "inputs_sha256": lock["inputs_sha256"],
        "script_sha256": lock["script_sha256"],
        "selected_case_ids": [r["case_id"] for r in lock["selected_cases"]],
        "observation_count": len(lock["observations"]),
        "raw_feature_comparisons": len(feature_rows),
        "head_prediction_rows": len(prediction_rows),
        "cross_backbone_action_comparisons": len(comparisons),
        "within_backbone_anchor_comparisons": len(drifts),
        "predicted_actions_executed": False,
        "runtime": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "mujoco": mujoco.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "transformers_source_root": os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT", "native environment"),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        },
        "outputs_sha256": outputs,
    }


def write_report(feature_rows, comparisons, drifts, observations, anchors) -> None:
    fixed = [r for r in comparisons if r["anchor_role"] == "fixed_epoch250"]
    bestdev = [r for r in comparisons if r["anchor_role"] == "best_dev_probe"]
    raw_cos = [float(r["raw_image_cosine"]) for r in feature_rows]
    raw_l2 = [float(r["raw_image_relative_l2"]) for r in feature_rows]
    fixed_norm = [float(r["normalized_prefix_mean_abs_difference"]) for r in fixed]
    fixed_target = [float(r["target_prefix_mean_abs_difference_arithmetic_all_dimensions"])
                    for r in fixed]
    fixed_joint = [float(r["target_prefix_mean_abs_difference_arm_joints_radians"])
                   for r in fixed]
    fixed_gripper = [float(r["target_prefix_mean_abs_difference_grippers_configured_units"])
                     for r in fixed]
    fixed_adapted_cos = [float(r["adapted_token_cosine"]) for r in fixed]
    fixed_context_cos = [float(r["adapter_context_cosine"]) for r in fixed]
    fixed_condition_cos = [float(r["combined_condition_cosine"]) for r in fixed]
    best_joint = [float(r["target_prefix_mean_abs_difference_arm_joints_radians"])
                  for r in bestdev]
    best_gripper = [float(r["target_prefix_mean_abs_difference_grippers_configured_units"])
                    for r in bestdev]
    candidates = summarize_directional_candidates()
    stable = [r for r in candidates if r["opposite_stable_direction_candidate"]]
    sample_ids = sorted({(int(r["training_seed"]), int(r["initial_state_id"]),
                          r["winner_direction"]) for r in observations})
    lines = [
        "# ALOHA identical-input VLM and action-head probe", "",
        "## Question and scope", "",
        "On a few archived ALOHA paths, do the frozen layer-16 features differ on the same image/instruction, and do the trained adapters and action decoders turn identical image/state inputs and identical diffusion noise into different target commands?",
        "",
        "This is an exploratory prediction query, not a rollout. It does not execute predicted actions. Starts were selected using fixed-window outcomes, so the sample is outcome-conditioned and is not an estimate of benchmark performance.",
        "",
        "## Locked cases and S10 input", "",
        "For each seed and fixed-window win direction, the selector chose the lowest initial-state ID among verified matched paths where the winner's R4 is visible in the common saved trajectory. The six selected starts are:",
        "",
        "| Seed | Fixed-window winner | Initial state |", "|---:|---|---:|",
    ]
    for seed, start, direction in sample_ids:
        lines.append(f"| {seed} | {direction} | {start} |")
    lines.extend(["", "Each selected reset contributes two input snapshots: one captured from each model's own saved path at its S10 confirmation, for 12 exact image/state inputs. The two saved paths generally reach S10 at different simulator states; only the cross-backbone comparison within each captured snapshot uses identical image and state. The simulator is replayed only with archived actions through S10; initial reset image/state, each transition's state and reward, and S10 confirmation are checked.",
                  "", "S10 means ten consecutive simulator steps with right/donor-finger–cube contact and no cube/table contact. It does not impose an explicit lift-height threshold. S10 is not assumed to be a native replan. All observations record S10's step modulo 8, the last action before the next native replan, and the next action before which that replan query occurs. When S10 is between boundaries, the probe is an artificial fresh query. Only the first 8 commands of each predicted 16-command chunk are summarized as the configured dispatch prefix; no command is executed. The remaining 8 are retained separately.",
                  "", "| Seed | Start | Source path | S10 action | Native replan? | Replan after action | Next query before action | Receiver gap at S10 | Donor / receiver / table contact |",
                  "|---:|---:|---|---:|---|---:|---:|---:|---|"])
    for row in observations:
        gap = "unmeasured" if row["receiver_surface_gap_cm_at_s10"] == "" else f"{float(row['receiver_surface_gap_cm_at_s10']):.2f} cm"
        contact = f"{row['donor_contact_at_s10']} / {row['receiver_contact_at_s10']} / {row['cube_table_contact_at_s10']}"
        lines.append(f"| {row['training_seed']} | {row['initial_state_id']} | {row['source_backbone_path']} | {row['s10_confirmation_action_step']} | {row['s10_is_native_replan_boundary']} | {row['native_replan_after_action_step']} | {row['next_native_query_before_action_step']} | {gap} | {contact} |")
    lines.extend(["", "![The exact model-input snapshots at S10](s10_input_contact_sheet.png)", "",
                  "The replan-after-action column names the last action in the previous chunk; the next fresh prediction is queried before the following action. A receiver gap is reported only when there is no receiver-finger/cube contact and no cube/table contact. It is a geometric measurement, not a grasp judgement.",
                  "", "## Checkpoints and exact input matching", "",
                  "The primary cross-backbone comparison uses the fixed epoch-250 checkpoints for every seed, matching the final progression endpoint. The epoch-25 sensitivity anchor is the minimum-validation-loss saved checkpoint; each separate later sensitivity anchor is selected by best development-probe success, with earliest epoch breaking ties. These variable best-dev epochs are not used to explain the fixed-250 result. No final-test outcome selected an anchor.",
                  "", "| Backbone | Seed | Epoch-25 dev SR | Best-dev epoch | Best-dev SR | Epoch-250 dev SR |",
                  "|---|---:|---:|---:|---:|---:|"])
    for model in ("GR00T", "Qwen"):
        for seed in SEEDS:
            l = next(a for a in anchors if a["backbone"] == model and a["training_seed"] == seed and a["anchor_role"] == "min_validation_loss")
            b = next(a for a in anchors if a["backbone"] == model and a["training_seed"] == seed and a["anchor_role"] == "best_dev_probe")
            f = next(a for a in anchors if a["backbone"] == model and a["training_seed"] == seed and a["anchor_role"] == "fixed_epoch250")
            lines.append(f"| {model} | {seed} | {100*l['development_success']:.0f}% | {b['checkpoint_epoch']} | {100*b['development_success']:.0f}% | {100*f['development_success']:.0f}% |")
    lines.extend(["", "All 18 selected checkpoint configs passed an exact parity check on state/action means and standard deviations, dimensions, action chunk and replan horizons, flow steps, adapter/DiT sizes, and task text. For a given observation, both native backbone+head pairs therefore receive exactly the same resized image bytes, raw and normalized 14-D joint state, fixed task instruction, and explicit N(0,I) tensor. Paired-action records include equality flags for image, raw state, normalized state, normalization statistics, output scales, and noise. The same explicit noise is materialized once and reused bitwise across both backbones and all three anchors. The script verifies the explicit-noise Euler sampler against the production sampler before collection. One noise draw per input is exploratory; it does not estimate output variation across diffusion noise.",
                  "", "The frozen GR00T weights are loaded from `asset/models/groot_n17_3b`; the Qwen weights from `asset/models/qwen3_vl_2b`. GR00T uses Cosmos tokenizer/processor assets from `asset/models/cosmos_reason2_2b`. The protocol lock contains SHA-256 hashes for those weight, config, and processor files plus the loader source; the checkpoint provenance also validates live encoder assets against training.",
                  "", "Raw layer-16 vectors, input IDs/masks, adapter tokens, the 512-D adapter context, the full context-plus-normalized-state condition vector, normalized action chunks, de-normalized target chunks, and noise tensors are retained in NPZ files. Input/output hashes are in CSVs and manifest.",
                  "", "## Results", "",
                  f"On the 12 shared inputs, the frozen image-token vectors have median cosine similarity {np.median(raw_cos):.3f} (range {min(raw_cos):.3f}–{max(raw_cos):.3f}) and median relative L2 distance {np.median(raw_l2):.3f}. When image grids differ, the comparison uses pooled image-token means and the CSV labels that case; non-image tokens are compared only as pooled means because chat wrappers/tokenization may not align.",
                  "",
                  "At fixed epoch 250, this gives a direct summary of how the signal changes through the pipeline:",
                  "",
                  "| Stage | Cross-backbone median comparison |",
                  "|---|---|",
                  f"| Frozen layer-16 image vectors | cosine {np.median(raw_cos):.3f}; relative L2 {np.median(raw_l2):.3f} |",
                  f"| Adapter output tokens | cosine {np.median(fixed_adapted_cos):.3f} |",
                  f"| Pooled adapter context | cosine {np.median(fixed_context_cos):.3f} |",
                  f"| Context concatenated with normalized state | cosine {np.median(fixed_condition_cos):.3f} |",
                  f"| First 8 normalized action commands | mean absolute gap {np.median(fixed_norm):.4f} |",
                  f"| De-normalized arm-joint targets | mean absolute gap {np.median(fixed_joint):.4f} rad |",
                  f"| De-normalized gripper targets | mean absolute gap {np.median(fixed_gripper):.4f} configured units |",
                  "",
                  "These layer-16 cosine and distance values describe raw coordinates without aligning the two representation spaces; they do not show that one backbone is a direct vector transform of the other.",
                  f"An arithmetic mean over all 14 target coordinates would be {np.median(fixed_target):.4f}, but it mixes radians and gripper units and has no single physical unit. The separate per-head best-dev sensitivity has median gaps of {np.median(best_joint):.4f} rad for arm joints and {np.median(best_gripper):.4f} configured units for grippers; its variable checkpoint epochs make it secondary.",
                  "",
                  "The action-target heatmap reports per-dimension gaps, not a single physically uniform distance: arm joints use radians; dimensions 6 and 13 use configured gripper target units. The decoder's full conditioning vector is the 512-D adapter context concatenated with the normalized 14-D robot state; both parts are saved separately and the combined vector is retained. These measurements show what entered the decoder and what it predicted, but do not isolate the causal contribution of state or features.",
                  "",
                  f"The within-backbone checkpoint sensitivity table contains {len(drifts)} paired input comparisons. It contrasts epoch 25 against each head's best development-probe anchor and against fixed epoch 250. The outputs changed as the head trained, but this alone does not identify why the backbone comparison changes.",
                  "",
                  "![Raw frozen layer-16 feature comparison](raw_layer16_feature_comparison.png)", "",
                  "![Fixed epoch-250 action target difference](action_target_difference_epoch250.png)", "",
                  "![Same-backbone action checkpoint sensitivity](same_backbone_anchor_sensitivity.png)", "",
                  "## Interpretation and gate", ""])
    if stable:
        lines.append(f"The exploratory direction screen flagged {len(stable)} action-dimension/step combinations where Qwen-minus-GR00T signs were consistent across all three independent seed pairs within each win direction and reversed between directions. The two path snapshots per pair were collapsed to one median before counting seeds. These are candidate locations for a later controlled intervention, not evidence of causation. See directional_candidate_summary.csv.")
    else:
        lines.append("The predeclared screen found no action dimension/dispatch step with opposite Qwen-minus-GR00T signs repeated across all three independent seed pairs in both win directions. The two path snapshots per pair were treated as correlated and collapsed to one median, not counted as separate seed replicates. Therefore the probe does not identify a directional action candidate for same-state intervention. Keep the action-mechanism explanation open.")
    lines.extend(["",
                  "The selected observations came from paths with different outcomes and were chosen by outcome; state differences already reflect prior closed-loop behavior. A same-input prediction gap is a concrete model-output observation, not an explanation of a completed handoff. A later intervention is justified only if a specific direction repeats across seeds and win directions and remains plausible after the input-state comparison.",
                  "",
                  "## Reproduction", "",
                  "Using the existing vla environment from the repository root:",
                  "",
                  "    python scripts/analysis/probe_aloha_matched_action.py --capture-only",
                  "    python scripts/analysis/probe_aloha_matched_action_overlay.py",
                  "    python tests/test_aloha_matched_action_probe.py",
                  "",
                  "The first command recreates the 12 S10 images/states from saved actions and writes the protocol lock. Review protocol_lock.json, selected_cases.csv, and case_observations.csv before running the CUDA inference. The second command validates all locked hashes and does not step predicted actions."])
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(
        "# ALOHA matched-input probe reproduction\n\n"
        "Use the existing vla environment, from the repository root:\n\n"
        "    python scripts/analysis/probe_aloha_matched_action.py --capture-only\n"
        "    python scripts/analysis/probe_aloha_matched_action_overlay.py\n"
        "    python tests/test_aloha_matched_action_probe.py\n\n"
        "The capture step replays saved actions only to reconstruct S10 observations. "
        "The inference step requires CUDA and compares both native heads on exact shared "
        "image/state inputs with explicit common noise. It never steps predicted actions. "
        "See protocol_lock.json and report.md for selection, checkpoint, and limitation details.\n",
        encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--capture-only", action="store_true",
                       help="Replay saved paths to capture and lock S10 input observations.")
    modes.add_argument("--run-inference", action="store_true",
                       help="Run the locked identical-input prediction query on CUDA.")
    args = parser.parse_args()
    if args.capture_only:
        capture_only()
    else:
        run_inference()


if __name__ == "__main__":
    main()
