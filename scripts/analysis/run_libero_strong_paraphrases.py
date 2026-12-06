"""Evaluate one substantive same-goal rewording for each LIBERO-Goal task.

Canonical rollouts are reused from the verified v1 paraphrase run. This runner
performs only the new paraphrase rollouts and pairs them with those archived
canonical records after checking checkpoint, reset, sampling seed, and views.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from configs.registry import get_config
from envs.libero_env import (CAMERA, CAMERA_WRIST, LiberoAgent, _array_sha256,
                             load_init_states, make_env, run_episode)
from experiment_protocol import checkpoint_config, file_digest, sampling_seed, seed_everything
from scripts.eval_libero import load_policy
from scripts.evaluate import deterministic_inference

STUDY = "libero_progression_120_v1/c6854e3ff020/libero"
STARTS = (14, 34)
SEEDS = (3, 4, 5)
MODELS = {"exp05": "GR00T", "exp06": "Qwen"}
DEFAULT_CANONICAL = ROOT / "asset/durable/analysis/libero_paraphrases_v1"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def preflight_prompt_budgets(prompts: dict[int, dict]) -> None:
    """Check every fixed image-plus-text sequence against both endpoint budgets."""
    from PIL import Image

    for exp in MODELS:
        relative = f"{STUDY}/{exp}/seed_003/final_test"
        checkpoint = ROOT / f"asset/durable/libero/evaluation_checkpoints/{relative}.pt"
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = checkpoint_config(get_config("libero", exp), checkpoint_data, "libero",
                                verify_live_encoder=True)
        del checkpoint_data
        vlm, head = load_policy(cfg, checkpoint, "cuda")
        image = Image.new("RGB", (cfg.lt_img_w, cfg.lt_img_h))
        for task_index, prompt in prompts.items():
            for label, text in (("canonical", prompt["canonical"]),
                                ("paraphrase", prompt["paraphrase"])):
                inputs = vlm.build_vlm_inputs([[image, image]], [text], "cuda")
                real_tokens = int(inputs["attention_mask"].sum().item())
                if real_tokens > int(cfg.img_seq_len):
                    raise ValueError(
                        f"{exp} task {task_index} {label} uses {real_tokens} tokens, "
                        f"exceeding the {cfg.img_seq_len}-token budget")
        del head, vlm
        torch.cuda.empty_cache()


def main() -> None:
    from libero.libero import benchmark, get_libero_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--canonical-dir", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true",
                        help="Validate all prompts, canonical records, checkpoints, and resets without inference")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    task_manifest = read_json(args.prompt_manifest)
    prompts = {int(row["task_index"]): row for row in task_manifest["prompts"]}
    deterministic_inference()
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks = [suite.get_task(i) for i in range(10)]
    if len(prompts) != 10:
        raise ValueError("Prompt manifest must contain exactly ten tasks")
    canonical_strings = {item.language.casefold().strip() for item in tasks}
    for index, task in enumerate(tasks):
        prompt = prompts[index]
        if prompt["canonical"] != task.language:
            raise ValueError(f"Task {index} canonical text differs from LIBERO")
        paraphrase = prompt["paraphrase"].strip()
        if not paraphrase or paraphrase.casefold().strip() in canonical_strings:
            raise ValueError(f"Task {index} paraphrase is empty or collides with a canonical instruction")

    canonical_dir = args.canonical_dir.resolve()
    manifest = {
        "schema": "libero_strong_paraphrase_v1",
        "protocol": "same-goal rewording, canonical records reused from exact v1 pairs",
        "starts": list(STARTS),
        "seeds": list(SEEDS),
        "tasks": 10,
        "models": list(MODELS.values()),
        "new_rollouts_expected": 120,
        "training_performed": False,
        "prompts_sha256": digest(args.prompt_manifest),
        "canonical_source_dir": str(canonical_dir.relative_to(ROOT)),
        "canonical_paired_results_sha256": digest(canonical_dir / "paired_results.csv"),
        "runner_sha256": file_digest(Path(__file__)),
        "environment_runner_sha256": file_digest(ROOT / "envs/libero_env.py"),
    }
    manifest_path = out / "design.json"
    if manifest_path.exists():
        old_manifest = read_json(manifest_path)
        if any(old_manifest.get(key) != value for key, value in manifest.items()):
            raise ValueError("Output directory already contains a different protocol")
    if not args.preflight:
        manifest["status"] = "running"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    model_rows = defaultdict(dict)
    for exp, model_name in MODELS.items():
        for seed in SEEDS:
            relative = f"{STUDY}/{exp}/seed_{seed:03}/final_test"
            checkpoint = ROOT / f"asset/durable/libero/evaluation_checkpoints/{relative}.pt"
            locked = read_json(ROOT / f"asset/durable/libero/evaluation_results/{relative}.json")
            checkpoint_hash = file_digest(checkpoint)
            if checkpoint_hash != locked["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed from the locked test result: {exp}/seed_{seed}")
            expected = {(row["task"], row["initial_state_id"]): row for row in locked["results"]}
            pending = []
            for task_index in range(10):
                for start in STARTS:
                    key = (model_name, seed, task_index, start)
                    near_path = out / f"{exp}_s{seed}_t{task_index}_r{start}_paraphrase.json"
                    canonical_path = canonical_dir / f"{exp}_s{seed}_t{task_index}_r{start}_canonical.json"
                    if not canonical_path.exists():
                        raise FileNotFoundError(f"Missing reusable canonical record: {canonical_path}")
                    canonical = read_json(canonical_path)
                    ref = expected[task_index, start]
                    sample = sampling_seed("libero", seed, task_index, start)
                    checks = {
                        "model": (canonical["model"], model_name),
                        "seed": (canonical["seed"], seed),
                        "task": (canonical["task"], task_index),
                        "start": (canonical["start"], start),
                        "canonical condition": (canonical["condition"], "canonical"),
                        "canonical wording": (canonical["instruction"], tasks[task_index].language),
                        "checkpoint": (canonical["checkpoint_sha256"], checkpoint_hash),
                        "sampling seed": (canonical["sampling_seed"], sample),
                        "environment seed": (canonical["environment_seed"], ref["environment_seed"]),
                        "archived success": (canonical["archived_canonical_success"], ref["success"]),
                    }
                    for label, (actual, wanted) in checks.items():
                        if actual != wanted:
                            raise ValueError(f"Reusable canonical {label} mismatch in {canonical_path}")
                    if _array_sha256(load_init_states(tasks[task_index])[start]) != ref["libero_init_state_sha256"]:
                        raise ValueError(f"Locked initial state changed: task {task_index}, start {start}")
                    if near_path.exists():
                        near = read_json(near_path)
                        if (near["checkpoint_sha256"] != checkpoint_hash or
                                near["instruction"] != prompts[task_index]["paraphrase"]):
                            raise ValueError(f"Existing paraphrase record differs from this design: {near_path}")
                        model_rows[key]["canonical"] = canonical
                        model_rows[key]["paraphrase"] = near
                    else:
                        pending.append((task_index, start, canonical, near_path))
                        model_rows[key]["canonical"] = canonical

            if args.preflight:
                continue
            if not pending:
                continue
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
            cfg = checkpoint_config(get_config("libero", exp), checkpoint_data, "libero",
                                    verify_live_encoder=True)
            del checkpoint_data
            if cfg.n_views != 2 or cfg.sim_max_steps != 400:
                raise ValueError("Expected the locked two-camera, 400-step LIBERO protocol")
            vlm, head = load_policy(cfg, checkpoint, "cuda")
            agent = LiberoAgent(vlm, head, cfg, "cuda")
            for task_index, task in enumerate(tasks):
                task_pending = [item for item in pending if item[0] == task_index]
                if not task_pending:
                    continue
                states = load_init_states(task)
                bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                env = make_env(str(bddl), cfg)
                try:
                    for _, start, canonical, path in task_pending:
                        ref = expected[task_index, start]
                        sample = sampling_seed("libero", seed, task_index, start)
                        if _array_sha256(states[start]) != ref["libero_init_state_sha256"]:
                            raise ValueError(f"Locked LIBERO reset changed for task {task_index}, start {start}")
                        view_hashes = []

                        def capture(step, wrapped, obs, action, done):
                            if step == 0:
                                view_hashes.extend(_array_sha256(np.asarray(obs[name]))
                                                   for name in (CAMERA, CAMERA_WRIST))

                        seed_everything(sample)
                        outcome = run_episode(
                            env, agent, cfg, prompts[task_index]["paraphrase"],
                            seed=ref["environment_seed"], init_state=states[start],
                            frame_callback=capture)
                        if outcome["initial_state_sha256"] != canonical["state_hash"]:
                            raise ValueError(f"Initial state differs from reused canonical for task {task_index}, start {start}")
                        if view_hashes != canonical["view_hashes"]:
                            raise ValueError(f"Initial camera views differ from reused canonical for task {task_index}, start {start}")
                        record = {
                            "model": model_name, "seed": seed, "task": task_index, "start": start,
                            "condition": "paraphrase", "instruction": prompts[task_index]["paraphrase"],
                            "success": bool(outcome["success"]), "steps": int(outcome["steps"]),
                            "canonical_success": bool(canonical["success"]),
                            "canonical_source": str((canonical_dir / f"{exp}_s{seed}_t{task_index}_r{start}_canonical.json").relative_to(ROOT)),
                            "canonical_source_sha256": digest(canonical_dir / f"{exp}_s{seed}_t{task_index}_r{start}_canonical.json"),
                            "canonical_prompt": canonical["instruction"],
                            "sampling_seed": sample, "environment_seed": ref["environment_seed"],
                            "view_hashes": view_hashes, "state_hash": outcome["initial_state_sha256"],
                            "checkpoint_sha256": checkpoint_hash,
                        }
                        temp = path.with_suffix(".partial")
                        temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
                        temp.replace(path)
                        model_rows[(model_name, seed, task_index, start)]["paraphrase"] = record
                        print(f"{model_name} seed={seed} task={task_index} start={start} paraphrase success={record['success']}", flush=True)
                finally:
                    env.close()
            del agent, head, vlm
            torch.cuda.empty_cache()

    if args.preflight:
        preflight_prompt_budgets(prompts)
        manifest["status"] = "preflight_passed"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print("Preflight passed for all 20 prompts on both endpoint token budgets and 120 matched comparisons", flush=True)
        return

    paired = []
    for key, conditions in sorted(model_rows.items()):
        if set(conditions) != {"canonical", "paraphrase"}:
            raise ValueError(f"Incomplete canonical/paraphrase pair: {key}")
        canonical, paraphrase = conditions["canonical"], conditions["paraphrase"]
        if canonical["state_hash"] != paraphrase["state_hash"] or canonical["view_hashes"] != paraphrase["view_hashes"]:
            raise ValueError(f"Matched start/view verification failed: {key}")
        if canonical["sampling_seed"] != paraphrase["sampling_seed"]:
            raise ValueError(f"Sampling seed differs: {key}")
        paired.append({
            "model": key[0], "seed": key[1], "task": key[2], "start": key[3],
            "canonical_success": bool(canonical["success"]),
            "paraphrase_success": bool(paraphrase["success"]),
            "canonical_only": bool(canonical["success"] and not paraphrase["success"]),
            "paraphrase_only": bool(paraphrase["success"] and not canonical["success"]),
            "both_success": bool(canonical["success"] and paraphrase["success"]),
            "both_fail": bool(not canonical["success"] and not paraphrase["success"]),
            "canonical_prompt": canonical["instruction"],
            "paraphrase_prompt": paraphrase["instruction"],
            "canonical_source_sha256": paraphrase["canonical_source_sha256"],
            "checkpoint_sha256": paraphrase["checkpoint_sha256"],
            "state_hash": canonical["state_hash"],
            "view_hashes": json.dumps(canonical["view_hashes"]),
        })
    if len(paired) != 120:
        raise ValueError(f"Expected 120 matched comparisons, got {len(paired)}")
    with (out / "paired_comparisons.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    manifest["status"] = "complete"
    manifest["completed_comparisons"] = len(paired)
    manifest["paraphrase_rollouts"] = 120
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Verified 120 matched canonical/paraphrase comparisons", flush=True)


if __name__ == "__main__":
    main()
