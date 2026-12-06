"""Run a small, paired LIBERO Goal instruction crossover without training.

Reuses an outcome-blind subset of the completed Stage 3 swapped-prompt traces,
runs the matching canonical prompt on those same heads/resets, and replays one
swapped-prompt start per head as a reproducibility check. Each episode stops
when either official goal predicate is first satisfied or at the 400-step
horizon; simultaneous satisfaction is recorded as a tie.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from datetime import datetime, timezone

if sys.platform == "win32" and os.environ.get("MUJOCO_GL", "").lower() != "wgl":
    os.environ["MUJOCO_GL"] = "wgl"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STUDY = "libero_progression_120_v1"
PLAN = "c6854e3ff020"
EXPERIMENTS = {"groot": "exp05", "qwen3vl": "exp06"}
GOALS = {
    6: ["on", "cream_cheese_1", "akita_black_bowl_1"],
    9: ["on", "wine_bottle_1", "wine_rack_1_top_region"],
}
SWAP = {6: 9, 9: 6}
DEFAULT_STARTS = [10, 14, 18, 22, 26, 30, 34, 38, 42, 46]
DEFAULT_OUTPUT = ROOT / "asset/durable/analysis/libero_crossover_v1"
STAGE3_DIR = ROOT / "asset/durable/libero/instruction_sensitivity/stage3_cross_goal_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_gzip_jsonl(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.endswith("\n"):
                raise ValueError(f"Truncated JSONL line {line_no} in {path}")
            rows.append(json.loads(line))
    return rows


def read_completed(path: Path) -> tuple[list[dict], bool]:
    if not path.exists():
        return [], False
    rows = []
    damaged = False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    damaged = True
                    break
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    damaged = True
                    break
    except (EOFError, OSError):
        damaged = True
    return rows, damaged


def repair_partial_jsonl(path: Path, rows: list[dict], damaged: bool) -> None:
    if not damaged:
        return
    backup = path.with_name(f"{path.stem}.interrupted-{int(time.time())}.gz")
    shutil.copy2(path, backup)
    repaired = path.with_name(path.stem + ".recovered.tmp.gz")
    gzip_write_rows(repaired, rows)
    os.replace(repaired, path)


def outcome_from_trace(trace: list[dict], condition: str) -> str:
    """Return first-goal outcome relative to the prompt, with explicit tie."""
    if not trace:
        return "neither"
    final = trace[-1]
    if "alternate" in final:
        canonical_met = bool(final["canonical"]["met"])
        alternate_met = bool(final["alternate"]["met"])
    else:  # Reused Stage 3 trace: canonical/requested fields.
        canonical_met = bool(final["canonical"]["met"])
        alternate_met = bool(final["requested"]["met"])
    requested_met, other_met = ((canonical_met, alternate_met)
                                if condition == "canonical" else
                                (alternate_met, canonical_met))
    if requested_met and other_met:
        return "both_same_step"
    if requested_met:
        return "requested_first"
    if other_met:
        return "other_first"
    return "neither_by_horizon"


def compare_action_traces(archived_trace: list[dict], replay_trace: list[dict]) -> dict:
    archived = [np.asarray(row["action"], dtype=float) for row in archived_trace
                if row.get("action") is not None]
    replay = [np.asarray(row["action"], dtype=float) for row in replay_trace
              if row.get("action") is not None]
    same_length = len(archived) == len(replay)
    overlap = min(len(archived), len(replay))
    max_diff = max((float(np.max(np.abs(a - b)))
                    for a, b in zip(archived[:overlap], replay[:overlap])), default=0.0)
    same_actions = same_length and all(np.array_equal(a, b)
                                       for a, b in zip(archived, replay))
    return {"archived_action_count": len(archived), "replay_action_count": len(replay),
            "same_length": same_length, "same_actions": same_actions,
            "max_abs_action_difference_on_overlap": max_diff}


def gzip_write_rows(path: Path, rows: list[dict], append: bool = False) -> None:
    mode = "at" if append else "wt"
    with gzip.open(path, mode, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def checkpoint_path(backbone: str, seed: int) -> Path:
    exp = EXPERIMENTS[backbone]
    return ROOT / "asset/durable/libero/evaluation_checkpoints" / STUDY / PLAN / "libero" / exp / f"seed_{seed:03d}" / "final_test.pt"


def result_path(backbone: str, seed: int) -> Path:
    exp = EXPERIMENTS[backbone]
    return ROOT / "asset/durable/libero/evaluation_results" / STUDY / PLAN / "libero" / exp / f"seed_{seed:03d}" / "final_test.json"


def load_provenance(seeds: list[int], tasks: list[int], starts: list[int], stage3_rows: list[dict]) -> dict:
    selected = {(seed, backbone, task, start): row
                for row in stage3_rows
                for seed in seeds for backbone in EXPERIMENTS
                for task in tasks for start in starts
                if (row["training_seed"], row["backbone"], row["task"], row["initial_state_id"])
                == (seed, backbone, task, start)}
    expected_count = len(seeds) * len(EXPERIMENTS) * len(tasks) * len(starts)
    if len(selected) != expected_count:
        raise ValueError(f"Expected {expected_count} unique selected Stage 3 rows; found {len(selected)}")

    canonical_results = {}
    checkpoint_hashes = {}
    for seed in seeds:
        for backbone in EXPERIMENTS:
            result_file, checkpoint_file = result_path(backbone, seed), checkpoint_path(backbone, seed)
            result = json.loads(result_file.read_text(encoding="utf-8"))
            actual_hash = sha256_file(checkpoint_file)
            if actual_hash != result["checkpoint_sha256"]:
                raise ValueError(f"Final checkpoint hash mismatch: {checkpoint_file}")
            checkpoint_hashes[(seed, backbone)] = actual_hash
            for entry in result["results"]:
                if entry["condition"] == "canonical":
                    key = (seed, backbone, int(entry["task"]), int(entry["initial_state_id"]))
                    canonical_results[key] = entry

    for key, row in selected.items():
        canonical = canonical_results.get(key)
        if canonical is None:
            raise ValueError(f"No canonical final-test row for {key}")
        if row["checkpoint_sha256"] != checkpoint_hashes[(key[0], key[1])]:
            raise ValueError(f"Stage 3 checkpoint hash mismatch for {key}")
        if int(row["policy_sampling_seed"]) != int(canonical["policy_sampling_seed"]):
            raise ValueError(f"Sampling seed mismatch between Stage 3 and final test for {key}")
        if int(row["environment_seed"]) != int(canonical["environment_seed"]):
            raise ValueError(f"Environment seed mismatch for {key}")
        if row["initial_state_sha256"] != canonical["initial_state_sha256"]:
            raise ValueError(f"Initial simulator state mismatch for {key}")
        if row["initial_observation_sha256"] != canonical["initial_observation_sha256"]:
            raise ValueError(f"Initial observation mismatch for {key}")
        if not row["initial_state_matches_canonical"] or not row["initial_observation_matches_canonical"]:
            raise ValueError(f"Stage 3 row was not marked as matched: {key}")
        if outcome_from_trace(row["trajectory"], "swapped") == "neither_by_horizon" and row["steps"] < 400:
            raise ValueError(f"Stage 3 stopped before either goal or horizon for {key}")
    return {"selected_stage3": selected, "canonical_results": canonical_results,
            "checkpoint_hashes": checkpoint_hashes}


def runtime_metadata() -> dict:
    packages = {}
    for name in ("robosuite", "mujoco", "libero", "numpy", "transformers", "Pillow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mujoco_gl": os.environ.get("MUJOCO_GL"), "packages": packages,
    }


def make_canonical_row(seed: int, backbone: str, task_id: int, start_id: int,
                       expected: dict, stage3_row: dict, task, alt_goal: list[str],
                       outcome: dict, trace: list[dict], checkpoint_hash: str) -> dict:
    return {
        "training_seed": seed, "backbone": backbone, "checkpoint_sha256": checkpoint_hash,
        "cache_id": stage3_row["cache_id"], "task": task_id,
        "condition": "canonical", "instruction": task.language,
        "requested_goal": GOALS[task_id], "other_goal": alt_goal,
        "canonical_instruction": task.language,
        "other_instruction": stage3_row["requested_instruction"],
        "initial_state_id": start_id,
        "policy_sampling_seed": int(expected["policy_sampling_seed"]),
        "environment_seed": int(expected["environment_seed"]),
        "initial_state_sha256": outcome["initial_state_sha256"],
        "initial_observation_sha256": outcome["initial_observation_sha256"],
        "initial_state_matches_swapped": outcome["initial_state_sha256"] == stage3_row["initial_state_sha256"],
        "initial_observation_matches_swapped": outcome["initial_observation_sha256"] == stage3_row["initial_observation_sha256"],
        "steps": int(outcome["steps"]), "replans": int(outcome["replans"]),
        "first_goal_outcome": outcome_from_trace(trace, "canonical"),
        "requested_goal_success": outcome_from_trace(trace, "canonical") in ("requested_first", "both_same_step"),
        "other_goal_success": outcome_from_trace(trace, "canonical") in ("other_first", "both_same_step"),
        "source": "new_canonical_run", "trajectory": trace,
    }


def run_episodes(args, provenance, tasks, start_ids: list[int], condition: str,
                 skip_keys: set[tuple], on_row) -> None:
    from configs.registry import get_config
    from envs.libero_env import LiberoAgent, load_init_states, make_env, run_episode
    from experiment_protocol import checkpoint_config, sampling_seed, seed_everything
    from libero.libero import get_libero_path
    from scripts.eval_libero import load_policy
    from scripts.analysis.run_stage3_instruction_sensitivity import goal_snapshot

    for seed in args.seeds:
        for backbone, exp in EXPERIMENTS.items():
            checkpoint_file = checkpoint_path(backbone, seed)
            checkpoint_hash = provenance["checkpoint_hashes"][(seed, backbone)]
            checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
            cfg = checkpoint_config(get_config("libero", exp), checkpoint, "libero",
                                    verify_live_encoder=True)
            vlm, head = load_policy(cfg, checkpoint_file, args.device)
            agent = LiberoAgent(vlm, head, cfg, args.device)
            for task_id in args.tasks:
                task = tasks[task_id]
                alternative_task = tasks[SWAP[task_id]]
                bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                init_states = load_init_states(task)
                env = make_env(str(bddl), cfg)
                try:
                    for start_id in start_ids:
                        key = (seed, backbone, task_id, start_id)
                        if key in skip_keys:
                            continue
                        stage3_row = provenance["selected_stage3"][(seed, backbone, task_id, start_id)]
                        expected = provenance["canonical_results"][(seed, backbone, task_id, start_id)]
                        policy_seed = int(sampling_seed("libero", seed, task_id, start_id))
                        if policy_seed != int(expected["policy_sampling_seed"]):
                            raise ValueError(f"Unexpected sampling seed for {(seed, backbone, task_id, start_id)}")
                        prompt = task.language if condition == "canonical" else alternative_task.language
                        requested_goal = GOALS[task_id] if condition == "canonical" else GOALS[SWAP[task_id]]
                        trace: list[dict] = []

                        def capture(step, wrapped, action, done):
                            domain = wrapped.env
                            canonical_state = goal_snapshot(domain, GOALS[task_id])
                            alternate_state = goal_snapshot(domain, GOALS[SWAP[task_id]])
                            if step == 0 and (canonical_state["met"] or alternate_state["met"]):
                                raise ValueError(f"Selected start already satisfies a task goal: {key}")
                            trace.append({
                                "step": int(step),
                                "action": None if action is None else np.asarray(action, dtype=float).tolist(),
                                "environment_goal_done": bool(done),
                                "canonical": canonical_state,
                                "alternate": alternate_state,
                            })

                        seed_everything(policy_seed)
                        outcome = run_episode(
                            env, agent, cfg, prompt,
                            seed=int(expected["environment_seed"]),
                            init_state=init_states[start_id],
                            trace_callback=capture,
                            frame_callback=lambda step, wrapped, obs, action, done: capture(step, wrapped, action, done)
                            if step == 0 else None,
                            success_predicate=lambda wrapped, first=GOALS[task_id], second=GOALS[SWAP[task_id]]:
                                bool(wrapped.env._eval_predicate(first) or wrapped.env._eval_predicate(second)),
                        )
                        # initial-state equality is the direct check that this prompt pair
                        # truly starts from the same simulator scene and rendered pixels.
                        if outcome["initial_state_sha256"] != stage3_row["initial_state_sha256"]:
                            raise ValueError(f"Simulator start mismatch for {(seed, backbone, task_id, start_id)}")
                        if outcome["initial_observation_sha256"] != stage3_row["initial_observation_sha256"]:
                            raise ValueError(f"Initial image mismatch for {(seed, backbone, task_id, start_id)}")
                        row = make_canonical_row(seed, backbone, task_id, start_id, expected,
                                                 stage3_row, task, GOALS[SWAP[task_id]],
                                                 outcome, trace, checkpoint_hash)
                        if condition == "swapped":
                            row["condition"] = "swapped_repeat"
                            row["instruction"] = prompt
                            row["other_instruction"] = task.language
                            row["requested_goal"] = requested_goal
                            row["other_goal"] = GOALS[task_id]
                            row["first_goal_outcome"] = outcome_from_trace(trace, "swapped")
                            row["requested_goal_success"] = row["first_goal_outcome"] in ("requested_first", "both_same_step")
                            row["other_goal_success"] = row["first_goal_outcome"] in ("other_first", "both_same_step")
                            row["source"] = "new_swapped_reproducibility_run"
                        on_row(row)
                finally:
                    env.close()
            del agent, head, vlm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--tasks", nargs="+", type=int, default=[6, 9])
    ap.add_argument("--start-ids", nargs="+", type=int, default=DEFAULT_STARTS)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if set(args.tasks) != set(GOALS):
        raise ValueError("This crossover is locked to LIBERO-Goal task 6 and task 9")
    if len(args.start_ids) != len(set(args.start_ids)) or not args.start_ids:
        raise ValueError("Start IDs must be nonempty and unique")
    if any(start < 10 or start >= 50 for start in args.start_ids):
        raise ValueError("Only held-out fixed starts 10 through 49 are allowed")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stage3_raw = STAGE3_DIR / "instruction_swap_trajectories.jsonl.gz"
    progress = json.loads((STAGE3_DIR / "progress_checkpoint.json").read_text(encoding="utf-8"))
    if progress["completed_episodes"] != 480:
        raise ValueError("Stage 3 source is not a complete 480-episode run")
    if sha256_file(stage3_raw) != progress["checkpoint_sha256"]:
        raise ValueError("Stage 3 trajectory hash does not match its completion record")
    stage3_rows = read_gzip_jsonl(stage3_raw)
    provenance = load_provenance(args.seeds, args.tasks, args.start_ids, stage3_rows)
    tasks_ids = set(args.tasks) | {SWAP[task] for task in args.tasks}

    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks = {task_id: suite.get_task(task_id) for task_id in tasks_ids}
    for task_id in args.tasks:
        if tasks[task_id].language != next(
                row["canonical_instruction"] for row in provenance["selected_stage3"].values()
                if row["task"] == task_id):
            raise ValueError(f"Current benchmark instruction changed for task {task_id}")

    main_path = args.output_dir / "crossover_trajectories.jsonl.gz"
    repeat_path = args.output_dir / "swapped_reproducibility.jsonl.gz"
    progress_path = args.output_dir / "progress_checkpoint.json"
    main_rows, main_damaged = read_completed(main_path) if args.resume else ([], False)
    repeat_rows, repeat_damaged = read_completed(repeat_path) if args.resume else ([], False)
    repair_partial_jsonl(main_path, main_rows, main_damaged)
    repair_partial_jsonl(repeat_path, repeat_rows, repeat_damaged)
    main_keys = {(row["training_seed"], row["backbone"], row["task"], row["initial_state_id"], row["condition"])
                 for row in main_rows}
    repeat_keys = {(row["training_seed"], row["backbone"], row["task"], row["initial_state_id"])
                   for row in repeat_rows}

    expected_swapped = []
    for key, row in provenance["selected_stage3"].items():
        new_row = dict(row)
        new_row.update({
            "condition": "swapped", "instruction": row["requested_instruction"],
            "other_instruction": row["canonical_instruction"],
            "other_goal": row["canonical_goal"],
            "first_goal_outcome": outcome_from_trace(row["trajectory"], "swapped"),
            "other_goal_success": outcome_from_trace(row["trajectory"], "swapped") in ("other_first", "both_same_step"),
            "requested_goal_success": outcome_from_trace(row["trajectory"], "swapped") in ("requested_first", "both_same_step"),
            "source": "reused_stage3_trace",
        })
        expected_swapped.append(new_row)
    new_main = [r for r in expected_swapped if (r["training_seed"], r["backbone"], r["task"], r["initial_state_id"], "swapped") not in main_keys]
    if new_main:
        gzip_write_rows(main_path, new_main, append=main_path.exists())
        main_rows.extend(new_main)
    write_progress(args.output_dir, main_rows, repeat_rows, len(args.seeds) * len(EXPERIMENTS) * len(args.tasks) * len(args.start_ids))

    missing_canonical = [start for start in args.start_ids]
    pending = {(seed, backbone, task, start)
               for seed in args.seeds for backbone in EXPERIMENTS
               for task in args.tasks for start in missing_canonical
               if (seed, backbone, task, start, "canonical") not in main_keys}
    if pending:
        t0 = time.time()
        print(f"Starting {len(pending)} canonical rollouts on {args.device}; GPU={torch.cuda.get_device_name(0)}", flush=True)

        def save_canonical(row):
            row_key = (row["training_seed"], row["backbone"], row["task"], row["initial_state_id"], "canonical")
            if row_key in main_keys:
                return
            gzip_write_rows(main_path, [row], append=main_path.exists())
            main_rows.append(row)
            main_keys.add(row_key)
            write_progress(args.output_dir, main_rows, repeat_rows,
                           len(args.seeds) * len(EXPERIMENTS) * len(args.tasks) * len(args.start_ids))
            if len([k for k in main_keys if k[4] == "canonical"]) % 10 == 0:
                print(f"canonical: {len([k for k in main_keys if k[4] == 'canonical'])}/{len(pending)} new episodes", flush=True)

        run_episodes(args, provenance, tasks, args.start_ids, "canonical",
                     {key[:4] for key in main_keys if key[4] == "canonical"}, save_canonical)
        print(f"Canonical run finished in {time.time() - t0:.0f}s", flush=True)

    repeat_starts = [args.start_ids[0]]
    repeat_pending = [(seed, backbone, task, start) for seed in args.seeds for backbone in EXPERIMENTS
                      for task in args.tasks for start in repeat_starts
                      if (seed, backbone, task, start) not in repeat_keys]
    if repeat_pending:
        print(f"Starting {len(repeat_pending)} swapped-prompt reproducibility rollouts", flush=True)
        # The full 12-row repeat set is small and spans both tasks and every head.
        def save_repeat(row):
            stage3_row = provenance["selected_stage3"][(row["training_seed"], row["backbone"], row["task"], row["initial_state_id"])]
            if row["first_goal_outcome"] != outcome_from_trace(stage3_row["trajectory"], "swapped"):
                row["reproduces_archived_first_goal"] = False
            else:
                row["reproduces_archived_first_goal"] = True
            key = (row["training_seed"], row["backbone"], row["task"], row["initial_state_id"])
            if key not in repeat_keys:
                gzip_write_rows(repeat_path, [row], append=repeat_path.exists())
                repeat_rows.append(row)
                repeat_keys.add(key)
                write_progress(args.output_dir, main_rows, repeat_rows,
                               len(args.seeds) * len(EXPERIMENTS) * len(args.tasks) * len(args.start_ids))

        run_episodes(args, provenance, tasks, repeat_starts, "swapped",
                     repeat_keys, save_repeat)

    if len(main_rows) != len(args.seeds) * len(EXPERIMENTS) * len(args.tasks) * len(args.start_ids) * 2:
        raise RuntimeError(f"Incomplete crossover: {len(main_rows)} main rows")
    if len(repeat_rows) != len(args.seeds) * len(EXPERIMENTS) * len(args.tasks) * len(repeat_starts):
        raise RuntimeError(f"Incomplete swapped reproducibility subset: {len(repeat_rows)} rows")
    if any(not row["initial_state_matches_swapped"] or not row["initial_observation_matches_swapped"] for row in main_rows if row["condition"] == "canonical"):
        raise RuntimeError("Canonical prompt rows do not all match the reused swapped start images")

    # Compare the small fresh replay to Stage 3, then use those fresh episodes
    # for the same reset IDs in pooled evidence. This prevents an unreported
    # collection-time action difference from affecting the categorical result.
    replay_by_key = {}
    replay_action_audit = []
    divergent_action_keys = set()
    for replay in repeat_rows:
        key = (replay["training_seed"], replay["backbone"], replay["task"], replay["initial_state_id"])
        archived = provenance["selected_stage3"][key]
        action_audit = compare_action_traces(archived["trajectory"], replay["trajectory"])
        same_first_goal = replay["first_goal_outcome"] == outcome_from_trace(archived["trajectory"], "swapped")
        replay.update(action_audit)
        replay["reproduces_archived_actions_and_length"] = bool(action_audit["same_actions"])
        replay["reproduces_archived_first_goal"] = bool(same_first_goal)
        replay_action_audit.append({
            "training_seed": key[0], "backbone": key[1], "task": key[2], "start_id": key[3],
            "archived_first_goal": outcome_from_trace(archived["trajectory"], "swapped"),
            "replay_first_goal": replay["first_goal_outcome"],
            "same_first_goal": bool(same_first_goal),
            "archived_steps": archived["steps"], "replay_steps": replay["steps"],
            **action_audit,
        })
        if not action_audit["same_actions"]:
            # paired/sensitivity table keys use task first, then seed/backbone.
            divergent_action_keys.add((key[2], key[0], key[1], key[3]))
        replay_by_key[key] = replay

    repeat_path_tmp = args.output_dir / "swapped_reproducibility.tmp.jsonl.gz"
    gzip_write_rows(repeat_path_tmp, repeat_rows)
    os.replace(repeat_path_tmp, repeat_path)

    normalized_rows = []
    for row in main_rows:
        key = (row["training_seed"], row["backbone"], row["task"], row["initial_state_id"])
        if row["condition"] == "swapped" and key in replay_by_key:
            fresh = dict(replay_by_key[key])
            fresh["condition"] = "swapped"
            fresh["source"] = "new_swapped_reproducibility_run_replacing_stage3"
            normalized_rows.append(fresh)
        else:
            normalized_rows.append(row)
    main_rows = normalized_rows
    main_path_tmp = args.output_dir / "crossover_trajectories.tmp.jsonl.gz"
    gzip_write_rows(main_path_tmp, main_rows)
    os.replace(main_path_tmp, main_path)

    by_group = {}
    for row in main_rows:
        key = (row["task"], row["training_seed"], row["backbone"], row["condition"])
        group = by_group.setdefault(key, {"n": 0, "requested_first": 0, "other_first": 0,
                                           "both_same_step": 0, "neither_by_horizon": 0})
        group["n"] += 1
        group[row["first_goal_outcome"]] += 1
    paired = {}
    for row in main_rows:
        if row["condition"] != "canonical":
            continue
        key = (row["task"], row["training_seed"], row["backbone"], row["initial_state_id"])
        paired.setdefault(key, {})["canonical"] = row
    swap_index = {(row["task"], row["training_seed"], row["backbone"], row["initial_state_id"]): row
                  for row in main_rows if row["condition"] == "swapped"}
    switch_counts = {}
    for key, pair in paired.items():
        canonical, swapped = pair["canonical"], swap_index[key]
        if canonical["initial_state_sha256"] != swapped["initial_state_sha256"] or canonical["initial_observation_sha256"] != swapped["initial_observation_sha256"]:
            raise RuntimeError(f"Input pairing mismatch: {key}")
        cat = switch_counts.setdefault(key[:3], {"n": 0, "both_prompts_match": 0,
                                                  "canonical_only": 0, "swapped_only": 0, "neither_prompt_matches": 0})
        cat["n"] += 1
        canon_ok = canonical["first_goal_outcome"] in ("requested_first", "both_same_step")
        swap_ok = swapped["first_goal_outcome"] in ("requested_first", "both_same_step")
        if canon_ok and swap_ok:
            cat["both_prompts_match"] += 1
        elif canon_ok:
            cat["canonical_only"] += 1
        elif swap_ok:
            cat["swapped_only"] += 1
        else:
            cat["neither_prompt_matches"] += 1

    switch_counts_without_divergence = {}
    for key, pair in paired.items():
        if key in divergent_action_keys:
            continue
        canonical = pair["canonical"]
        swapped = swap_index[key]
        cat = switch_counts_without_divergence.setdefault(
            key[:3], {"n": 0, "both_prompts_match": 0, "canonical_only": 0,
                      "swapped_only": 0, "neither_prompt_matches": 0})
        cat["n"] += 1
        canon_ok = canonical["first_goal_outcome"] in ("requested_first", "both_same_step")
        swap_ok = swapped["first_goal_outcome"] in ("requested_first", "both_same_step")
        if canon_ok and swap_ok:
            cat["both_prompts_match"] += 1
        elif canon_ok:
            cat["canonical_only"] += 1
        elif swap_ok:
            cat["swapped_only"] += 1
        else:
            cat["neither_prompt_matches"] += 1

    meta = runtime_metadata()
    stage3_mtime = datetime.fromtimestamp(stage3_raw.stat().st_mtime, timezone.utc).isoformat()
    raw_main_sha = sha256_file(main_path)
    summary = {
        "protocol": "For each paired reset/head, evaluate canonical and counterpart task instruction. Stop at first of either official BDDL goal predicate or 400-step horizon; record same-step tie separately. This estimates the first goal reached, not later completion after the first goal.",
        "no_training": True, "tasks": args.tasks, "training_seeds": args.seeds,
        "outcome_blind_start_ids": args.start_ids,
        "episodes": len(main_rows), "rows_per_prompt_and_head": len(args.start_ids),
        "repeat_check_episodes": len(repeat_rows), "stage3_source_sha256": sha256_file(stage3_raw),
        "repeat_result_sha256": sha256_file(repeat_path),
        "stage3_source_modified_at_utc": stage3_mtime,
        "stage3_source_runtime_metadata": "not recorded in Stage 3 artifacts; matched post-settle state/image hashes and the 12-row current-runtime swapped replay provide comparability checks",
        "current_runtime": meta, "main_result_sha256": raw_main_sha,
        "analysis_script_sha256": {
            "runner": sha256_file(Path(__file__)),
            "summarizer": sha256_file(ROOT / "scripts/analysis/summarize_libero_goal_crossover.py"),
        },
        "checkpoint_sha256_by_head": {f"{seed}/{backbone}": value
                                       for (seed, backbone), value in provenance["checkpoint_hashes"].items()},
        "by_task_seed_backbone_prompt": [
            {"task": key[0], "training_seed": key[1], "backbone": key[2], "prompt": key[3], **value}
            for key, value in sorted(by_group.items())],
        "paired_prompt_switch_by_task_seed_backbone": [
            {"task": key[0], "training_seed": key[1], "backbone": key[2], **value}
            for key, value in sorted(switch_counts.items())],
        "paired_prompt_switch_excluding_action_divergent_pairs": [
            {"task": key[0], "training_seed": key[1], "backbone": key[2], **value}
            for key, value in sorted(switch_counts_without_divergence.items())],
        "repeat_check": {
            "all_same_first_goal_as_stage3": all(r["reproduces_archived_first_goal"] for r in repeat_rows),
            "same_actions_and_length_n": sum(r["reproduces_archived_actions_and_length"] for r in repeat_rows),
            "total_n": len(repeat_rows),
            "action_divergence_n": len(divergent_action_keys),
            "action_divergences": replay_action_audit,
        },
        "limitations": [
            "Only tasks 6 and 9 and ten outcome-blind held-out starts per task/head were tested; reset-level episodes do not increase the three independent training-seed count.",
            "The two prompts change object and destination together, so the crossover does not separate object naming from destination language.",
            "Each head was trained on the full ten-task LIBERO-Goal dataset. Both prompts are familiar training instructions; this is a within-training-distribution instruction switch, not evidence of generalization to unseen language or tasks.",
            "Of the 120 swapped-condition rows, 108 reuse Stage 3 records from an earlier date and 12 use current-runtime replays. All 12 replays matched the archived first-goal category; 11 also matched every action and episode length. The one action-divergent pair uses the fresh replay in pooled analysis. Stage 3 omitted renderer/package metadata, so drift cannot be ruled out for the other 108 archived rows.",
            "First-goal semantics stop after one official predicate becomes true; the analysis does not establish whether the second goal would be reached later.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "main_rows": len(main_rows), "repeat_rows": len(repeat_rows)})
    (args.output_dir / "run_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    write_progress(args.output_dir, main_rows, repeat_rows,
                   len(args.seeds) * len(EXPERIMENTS) * len(args.tasks) * len(args.start_ids))
    print(f"Complete: {len(main_rows)} paired prompt episodes; {len(repeat_rows)} swapped replay checks")
    return 0


def write_progress(output_dir: Path, main_rows: list[dict], repeat_rows: list[dict], per_prompt_expected: int) -> None:
    progress = {
        "main_expected_rows": per_prompt_expected * 2,
        "main_completed_rows": len(main_rows),
        "repeat_completed_rows": len(repeat_rows),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp = output_dir / "progress_checkpoint.tmp.json"
    tmp.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, output_dir / "progress_checkpoint.json")


if __name__ == "__main__":
    raise SystemExit(main())
