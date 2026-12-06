"""Probe both frozen VLA heads at the archived ALOHA rescue forks.

The runner uses the exact saved fork image/state and archived shared x0. It
never executes predicted actions. A case's activations enter the analysis only
when both live first-eight command prefixes match their cached predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from scripts.analysis import run_aloha_balanced_pickup_probe as instrumentation
from scripts.analysis import run_aloha_component_command_swap as component

PARENT = ROOT / "docs/analysis/aloha_sustained_pickup/command_swap/run_v1"
OUT = ROOT / "docs/analysis/aloha_sustained_pickup/command_swap/feature_trace_v1"
FOLLOWUP = ROOT / "docs/analysis/aloha_donor_action_window/followup"
RUNNABLE_LOCK = ROOT / "docs/analysis/aloha_pickup_stages/runnable_v5/runnable_lock.json"
MODELS = ("GR00T", "Qwen")
MODEL_BACKBONES = {"GR00T": "groot", "Qwen": "qwen3vl"}
PREFIX = 8
TOLERANCE = 1e-4


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def finite_or_empty(value):
    value = float(value)
    return value if np.isfinite(value) else ""


def command_parity(live: np.ndarray, cached: np.ndarray,
                   tolerance: float = TOLERANCE) -> tuple[float, float, bool, bool]:
    live, cached = np.asarray(live), np.asarray(cached)
    if live.shape != (16, 14) or cached.shape != (16, 14):
        raise ValueError(f"Expected paired 16x14 command chunks, got {live.shape}/{cached.shape}")
    first8_error = float(np.max(np.abs(live[:PREFIX] - cached[:PREFIX])))
    full16_error = float(np.max(np.abs(live - cached)))
    return first8_error, full16_error, first8_error <= tolerance, full16_error <= tolerance


def signed_command_differences(gr00t: np.ndarray, qwen: np.ndarray,
                               local_winner: str) -> tuple[np.ndarray, np.ndarray]:
    gr00t, qwen = np.asarray(gr00t), np.asarray(qwen)
    if gr00t.shape != (16, 14) or qwen.shape != (16, 14):
        raise ValueError(f"Expected paired 16x14 command chunks, got {gr00t.shape}/{qwen.shape}")
    if local_winner not in MODELS:
        raise ValueError(f"Unknown local native winner: {local_winner}")
    qwen_minus_gr00t = qwen[:PREFIX] - gr00t[:PREFIX]
    winner_minus_loser = qwen_minus_gr00t if local_winner == "Qwen" else -qwen_minus_gr00t
    return qwen_minus_gr00t, winner_minus_loser


def output_capture_path(case_id: str, model: str, phase: str) -> Path:
    return OUT / "captures" / phase / f"{case_id}__{model}.npz"


def build_input_lock() -> dict:
    parent_manifest_path = PARENT / "run_manifest.json"
    parent_lock_path = PARENT / "input_lock.json"
    parent_summary_path = PARENT / "branch_summary.csv"
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    parent_lock = json.loads(parent_lock_path.read_text(encoding="utf-8"))
    if (parent_manifest.get("status") != "complete"
            or parent_manifest.get("schema") != "aloha_component_command_swap_run_v1"
            or sha_file(parent_lock_path) != parent_manifest.get("input_lock_sha256")
            or sha_file(parent_summary_path) != parent_manifest["summary_outputs"]["branch_summary.csv"]["sha256"]):
        raise ValueError("The archived component-swap output is incomplete or changed")
    if len(parent_lock.get("cases", [])) != 29 or parent_manifest.get("unique_physical_reset_hash_count") != 27:
        raise ValueError("Expected the locked 29 discordant seed-reset cases / 27 physical starts")
    runnable = json.loads(RUNNABLE_LOCK.read_text(encoding="utf-8"))
    task_text = runnable["common_fixed_task_text"]
    task_hash = hashlib.sha256(task_text.encode("utf-8")).hexdigest()
    if task_hash != runnable.get("common_fixed_task_text_sha256"):
        raise ValueError("Locked ALOHA task instruction hash differs")
    source_branches = read_csv(parent_summary_path)
    branch_by_key = {(r["case_id"], r["recipient_backbone"], r["branch_factor"]): r
                     for r in source_branches}
    if len(branch_by_key) != len(source_branches):
        raise ValueError("Duplicate recipient/factor rows in component-swap summaries")

    cases = []
    reset_hashes = set()
    for case in parent_lock["cases"]:
        case_id = case["case_id"]
        folder = FOLLOWUP / "cases" / case_id
        with np.load(folder / "fork_input.npz", allow_pickle=False) as archive:
            image = archive["image"].copy()
            state = archive["state"].copy()
            x0 = np.load(folder / "shared_x0.npy", allow_pickle=False)
            suffix = archive["common_suffix"].copy()
        meta = json.loads((folder / "fork_input.json").read_text(encoding="utf-8"))
        x0_meta = json.loads((folder / "shared_x0.json").read_text(encoding="utf-8"))
        if (component.array_sha(image) != case["fork_image_sha256"]
                or component.array_sha(state) != case["fork_agent_state_sha256"]
                or component.array_sha(x0) != case["shared_x0_sha256"]
                or sha_file(folder / "shared_x0.npy") != case["shared_x0_file_sha256"]
                or component.array_sha(suffix) != case["common_suffix_sha256"]
                or meta["fork_integration_state_sha256"] != case["fork_integration_state_sha256"]
                or x0_meta["selection_sha256"] != parent_lock["selection_sha256"]):
            raise ValueError(f"Saved observation/noise/suffix no longer matches the prior lock: {case_id}")
        for model in MODELS:
            commands = np.load(folder / f"commands_{model}.npy", allow_pickle=False)
            command_meta = json.loads((folder / f"commands_{model}.json").read_text(encoding="utf-8"))
            if (component.array_sha(commands) != case["commands_sha256_by_model"][model]
                    or sha_file(folder / f"commands_{model}.npy")
                    != case["command_file_sha256_by_model"][model]
                    or command_meta.get("commands_sha256") != component.array_sha(commands)
                    or command_meta.get("checkpoint_sha256") != case["checkpoint_sha256_by_model"][model]
                    or command_meta.get("shared_x0_sha256") != case["shared_x0_sha256"]
                    or command_meta.get("input_image_sha256") != case["fork_image_sha256"]
                    or command_meta.get("input_state_sha256") != case["fork_agent_state_sha256"]):
                raise ValueError(f"Cached {model} output/provenance differs from parent lock: {case_id}")
        outcome = {}
        for model in MODELS:
            native = branch_by_key.get((case_id, model, "native"))
            if native is None or native["primary_s10_status"] != case["local_native_status"][model]:
                raise ValueError(f"Native fork outcome differs from its locked case: {case_id}/{model}")
            donor = "Qwen" if model == "GR00T" else "GR00T"
            for factor in ("arm_only", "gripper_only"):
                branch = branch_by_key.get((case_id, model, factor))
                if branch is None:
                    raise ValueError(f"Missing component result for {case_id}/{model}/{factor}")
                outcome[f"{factor}_{model}_rescue"] = branch["rescue"] == "True"
                outcome[f"{factor}_{model}_loss"] = branch["loss"] == "True"
        winner = case["local_native_winner"]
        loser = "Qwen" if winner == "GR00T" else "GR00T"
        for factor in ("arm_only", "gripper_only"):
            rescue = outcome[f"{factor}_{loser}_rescue"]
            loss = outcome[f"{factor}_{winner}_loss"]
            outcome[f"{factor}_local_loser_rescued"] = rescue
            outcome[f"{factor}_local_winner_lost"] = loss
            outcome[f"{factor}_reciprocal_transfer"] = rescue and loss
            outcome[f"{factor}_effect_class"] = (
                "reciprocal_transfer" if rescue and loss else "loser_rescue_only" if rescue
                else "winner_loss_only" if loss else "no_transfer")
        reset_hashes.add(case["reset_hash"])
        cases.append({**case, **outcome,
                      "fork_input_path": str((folder / "fork_input.npz").relative_to(ROOT)).replace("\\", "/"),
                      "fork_input_sha256": sha_file(folder / "fork_input.npz"),
                      "shared_x0_path": str((folder / "shared_x0.npy").relative_to(ROOT)).replace("\\", "/"),
                      "shared_x0_json_sha256": sha_file(folder / "shared_x0.json"),
                      "image_sha256": component.array_sha(image),
                      "state_sha256": component.array_sha(state),
                      "x0_sha256": component.array_sha(x0),
                      "shared_suffix_sha256": component.array_sha(suffix)})
    if len(reset_hashes) != 27:
        raise ValueError("The fork cohort no longer has 27 distinct physical starts")
    return {
        "schema": "aloha_rescue_feature_trace_lock_v1", "status": "locked_for_same_input_queries",
        "parent_run_manifest_sha256": sha_file(parent_manifest_path),
        "parent_input_lock_sha256": sha_file(parent_lock_path),
        "parent_branch_summary_sha256": sha_file(parent_summary_path),
        "runnable_lock_sha256": sha_file(RUNNABLE_LOCK),
        "selection_sha256": parent_lock["selection_sha256"],
        "task_text": task_text, "task_text_sha256": task_hash,
        "seed_reset_case_count": len(cases), "unique_physical_reset_hash_count": len(reset_hashes),
        "local_native_winner_group_counts": {
            group: sum(c["local_native_winner_group"] == group for c in cases)
            for group in ("GR00T only", "Qwen only")},
        "models": list(MODELS), "first_eight_parity_tolerance": TOLERANCE,
        "sampling": "Archived shared_x0.npy is supplied unchanged; no noise reconstruction or random draw.",
        "preprocessing": "Same single RGB image, task text, and native probe.encode preprocessing as archived query producer.",
        "query_cases_smoke": {
            group: next(c["case_id"] for c in sorted(cases, key=lambda x: x["case_id"])
                        if c["local_native_winner_group"] == group)
            for group in ("GR00T only", "Qwen only")},
        "component_outcome_fields": ["arm_only_local_loser_rescued", "arm_only_local_winner_lost",
                                     "gripper_only_local_loser_rescued", "gripper_only_local_winner_lost"],
        "cases": cases,
    }


def verify_input_lock() -> dict:
    path = OUT / "input_lock.json"
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock != build_input_lock():
        raise ValueError("Fork inputs, cached actions or component results changed after lock")
    return lock


def prepare_native_runtime(lock: dict):
    runnable = json.loads(RUNNABLE_LOCK.read_text(encoding="utf-8"))
    overlay = runnable["model_asset_provenance"]["transformers_overlay"]
    package_root = Path(overlay["source_root"]).resolve()
    protocol = runnable["deterministic_inference_protocol"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = protocol["cublas_workspace_config"]
    wrapper = __import__("scripts.analysis.query_aloha_native_dispatches_overlay",
                         fromlist=["load_package"])
    original_version = importlib.metadata.version
    hub = wrapper.load_package(package_root, "huggingface_hub")
    importlib.metadata.version = lambda name: (
        str(hub.__version__) if name.lower().replace("_", "-") == "huggingface-hub"
        else original_version(name))
    transformers = wrapper.load_package(package_root, "transformers")
    os.environ["ACTION_OMNI_HF_OVERLAY_ROOT"] = package_root.as_posix()
    import torch
    expected_versions = {"transformers": overlay["transformers_version"],
                         "huggingface_hub": overlay["huggingface_hub_version"],
                         "torch": overlay["torch_version"]}
    observed_versions = {"transformers": str(transformers.__version__),
                         "huggingface_hub": str(hub.__version__), "torch": str(torch.__version__)}
    if observed_versions != expected_versions:
        raise RuntimeError(f"Locked native runtime mismatch: {observed_versions} != {expected_versions}")
    from scripts.analysis import query_aloha_native_dispatches as native
    native.verify_code_pins(runnable)
    overlay_runtime = native.verify_overlay_runtime(runnable)
    asset_check = native.branch.verify_model_asset_provenance(runnable)
    deterministic = native.enable_deterministic_inference(runnable)
    checkpoint_check = native.checkpoint_config_preflight(runnable, {3, 4, 5})
    if not checkpoint_check.get("normalization_stats_common_across_all_model_seeds"):
        raise RuntimeError("Checkpoint config preflight did not confirm common normalization statistics")
    if not torch.cuda.is_available():
        raise RuntimeError("The verified same-input feature trace requires the existing CUDA environment")
    return torch, native, {
        "versions": observed_versions, "overlay": overlay_runtime,
        "verified_model_assets": asset_check, "deterministic_settings": deterministic,
        "checkpoint_config_preflight": checkpoint_check,
    }


def tensor_storage(tensor, torch) -> tuple[np.ndarray, str]:
    cpu = tensor.detach().cpu().contiguous()
    if cpu.dtype == torch.bfloat16:
        return cpu.view(torch.uint16).numpy().copy(), "bfloat16_bits_uint16"
    return cpu.numpy().copy(), str(cpu.dtype).replace("torch.", "")


def query_one(lock_case: dict, model: str, native, torch, device: str,
              loaded_modules: tuple | None = None) -> tuple[dict, dict, list[dict]]:
    from PIL import Image
    seed = int(lock_case["training_seed"])
    owns_modules = loaded_modules is None
    if loaded_modules is None:
        vlm, head, cfg, result = native.flow.probe.load_modules(
            "aloha", MODEL_BACKBONES[model], seed, device)
    else:
        vlm, head, cfg, result = loaded_modules
    expected_checkpoint = lock_case["checkpoint_sha256_by_model"][model]
    if result.get("checkpoint_sha256") != expected_checkpoint:
        raise ValueError(f"Checkpoint changed for {lock_case['case_id']}/{model}")
    signature = native.branch.non_backbone_config_signature(cfg)
    runnable = json.loads(RUNNABLE_LOCK.read_text(encoding="utf-8"))
    if (str(cfg.task_text) != lock_case.get("task_text", runnable["common_fixed_task_text"])
            or signature != runnable["common_non_backbone_config_signature"]
            or (int(cfg.action_horizon), int(cfg.action_dim), int(cfg.num_flow_steps), int(cfg.inference_horizon))
            != (16, 14, 3, 8)):
        raise ValueError(f"Live head config differs from archived query config: {lock_case['case_id']}/{model}")
    folder = FOLLOWUP / "cases" / lock_case["case_id"]
    with np.load(folder / "fork_input.npz", allow_pickle=False) as archive:
        image = archive["image"].copy()
        state = archive["state"].copy()
    x0 = np.load(folder / "shared_x0.npy", allow_pickle=False)
    pil = Image.fromarray(image, mode="RGB")
    inputs = vlm.build_vlm_inputs([pil], [str(cfg.task_text)], device)
    tokens, image_mask = vlm.encode_vlm(inputs)
    if tokens.ndim != 3 or tokens.shape[0] != 1:
        raise ValueError(f"Expected a single layer-16 sequence for {lock_case['case_id']}/{model}")
    attention = inputs.get("attention_mask")
    if attention is None:
        valid_mask = torch.ones_like(image_mask, dtype=torch.bool)
    else:
        valid_mask = attention.bool()
        if valid_mask.shape[1] < image_mask.shape[1]:
            valid_mask = torch.nn.functional.pad(valid_mask, (0, image_mask.shape[1] - valid_mask.shape[1]), value=False)
        valid_mask = valid_mask[:, :image_mask.shape[1]]

    cached = np.load(folder / f"commands_{model}.npy", allow_pickle=False)
    metrics, action_targets, probe_result = instrumentation.inspect_action_head_query(
        head, cfg, tokens[0], image_mask[0], valid_mask[0], state,
        int(lock_case["source_policy_sampling_seed"]),
        int(lock_case["fork_action_index_zero_based"]) // 8, device,
        explicit_x0=x0, sample_with_x0=native.flow.native_sample_with_x0)
    raw_chunk = np.asarray(probe_result["raw_chunk"], dtype=np.float32)
    live_commands = native.flow.native_commands("aloha", raw_chunk[None, ...], cfg)[0].astype(np.float32)
    first8_error, full16_error, first8_pass, full16_pass = command_parity(live_commands, cached)
    # Retain raw bfloat16 bits and float32 values so storage is lossless and easy to inspect.
    raw_tokens, storage_dtype = tensor_storage(tokens[0], torch)
    feature_arrays = {
        "raw_layer16_tokens": raw_tokens,
        "layer16_tokens_float32": tokens[0].detach().float().cpu().numpy().copy(),
        "valid_token_mask": valid_mask[0].detach().cpu().numpy().astype(bool),
        "image_token_mask": image_mask[0].detach().cpu().numpy().astype(bool),
        "input_ids": inputs["input_ids"][0].detach().cpu().numpy().copy(),
        "image_grid_thw": (inputs["image_grid_thw"].detach().cpu().numpy().copy()
                           if "image_grid_thw" in inputs else np.zeros(0, np.int64)),
        "shared_x0": x0.copy(), "actions_raw_live": raw_chunk.copy(),
        "actions_target_live": live_commands.copy(), "actions_target_cached": cached.copy(),
    }
    for name, array in probe_result["details"]["features"].items():
        feature_arrays[f"feature_{name}"] = np.asarray(array).copy()
    for block_index, values in probe_result["details"].get("decoder_blocks", {}).items():
        feature_arrays[f"decoder_block_{block_index}"] = np.asarray(values).copy()
    query = {
        "case_id": lock_case["case_id"], "training_seed": seed,
        "initial_state_id": int(lock_case["initial_state_id"]),
        "local_native_winner_group": lock_case["local_native_winner_group"],
        "local_native_winner": lock_case["local_native_winner"], "backbone": model,
        "checkpoint_sha256": result["checkpoint_sha256"],
        "image_sha256": component.array_sha(image), "state_sha256": component.array_sha(state),
        "x0_sha256": component.array_sha(x0),
        "task_text": str(cfg.task_text),
        "task_text_sha256": hashlib.sha256(str(cfg.task_text).encode("utf-8")).hexdigest(),
        "raw_layer16_dtype": storage_dtype, "raw_layer16_shape": json.dumps(list(raw_tokens.shape)),
        "image_token_count": int(image_mask[0].sum().item()),
        "valid_nonimage_token_count": int((valid_mask[0] & ~image_mask[0]).sum().item()),
        "padding_token_count": int((~valid_mask[0]).sum().item()),
        "first8_max_abs_error_vs_cached": first8_error,
        "full16_max_abs_error_vs_cached": full16_error,
        "first8_parity_pass": first8_pass,
        "full16_parity_pass": full16_pass,
        "parity_tolerance": TOLERANCE,
        "policy_actions_executed": False,
        "feature_capture_eligible_only_if_both_heads_pass": True,
        "query_seconds": None,
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "feature_metrics": {name: finite_or_empty(value) for name, value in metrics.items()},
    }
    attention_rows = probe_result["attention"]
    if owns_modules:
        del head, vlm
    torch.cuda.empty_cache()
    return query, feature_arrays, attention_rows


def capture_queries(case_rows: list[dict], phase: str, native, torch) -> tuple[list[dict], dict, list[dict]]:
    queries, captures, attention = [], {}, []
    runner_sha256 = sha_file(Path(__file__).resolve())
    task_text_sha256 = json.loads(RUNNABLE_LOCK.read_text(encoding="utf-8"))["common_fixed_task_text_sha256"]
    by_seed = {seed: [row for row in case_rows if int(row["training_seed"]) == seed]
               for seed in (3, 4, 5)}
    for model in MODELS:
        for seed in (3, 4, 5):
            selected = by_seed[seed]
            if not selected:
                continue
            cached = {}
            if phase == "full":
                for case in selected:
                    path = output_capture_path(case["case_id"], model, phase)
                    if not path.is_file():
                        continue
                    query, arrays, attention_rows = read_capture(path)
                    expected = {
                        "case_id": case["case_id"], "training_seed": seed, "backbone": model,
                        "checkpoint_sha256": case["checkpoint_sha256_by_model"][model],
                        "image_sha256": case["image_sha256"], "state_sha256": case["state_sha256"],
                        "x0_sha256": case["x0_sha256"], "task_text_sha256": task_text_sha256,
                        "runner_sha256": runner_sha256,
                    }
                    mismatch = {key: (query.get(key), value) for key, value in expected.items()
                                if query.get(key) != value}
                    if mismatch:
                        raise ValueError(f"Existing per-query capture is stale or mismatched: {path}: {mismatch}")
                    cached[case["case_id"]] = (query, arrays, attention_rows)
            pending = [case for case in selected if case["case_id"] not in cached]
            loaded_modules = None
            if pending:
                print(f"[load] {model} seed {seed}: {len(pending)} same-input probes", flush=True)
                loaded_modules = native.flow.probe.load_modules(
                    "aloha", MODEL_BACKBONES[model], seed, "cuda")
            else:
                print(f"[resume] {model} seed {seed}: all {len(selected)} captures already verified", flush=True)
            try:
                for case in selected:
                    if case["case_id"] in cached:
                        query, arrays, attention_rows = cached[case["case_id"]]
                    else:
                        started = time.perf_counter()
                        query, arrays, attention_rows = query_one(
                            case, model, native, torch, "cuda", loaded_modules=loaded_modules)
                        query["query_seconds"] = round(time.perf_counter() - started, 3)
                        query["runner_sha256"] = runner_sha256
                        save_query_capture(case["case_id"], model, phase, arrays, query, attention_rows)
                    queries.append(query)
                    captures[(case["case_id"], model)] = arrays
                    attention.extend({"case_id": case["case_id"], "training_seed": seed,
                                      "local_native_winner_group": case["local_native_winner_group"],
                                      "backbone": model, **row} for row in attention_rows)
                    print(f"[query] {case['case_id']} / {model}: first8 parity={query['first8_parity_pass']} "
                          f"max={query['first8_max_abs_error_vs_cached']:.3g}", flush=True)
            finally:
                if loaded_modules is not None:
                    del loaded_modules
                    torch.cuda.empty_cache()
    return queries, captures, attention


def first_pair_failures(query_rows: list[dict]) -> list[dict]:
    by_case = {}
    for row in query_rows:
        by_case.setdefault(row["case_id"], {})[row["backbone"]] = row
    failures = []
    for case_id, pair in by_case.items():
        if set(pair) != set(MODELS) or not all(pair[model]["first8_parity_pass"] for model in MODELS):
            failures.append({"case_id": case_id,
                             "models_present": ",".join(sorted(pair)),
                             "failed_backbones": ",".join(m for m in MODELS
                                                         if m not in pair or not pair[m]["first8_parity_pass"]),
                             "max_error_by_backbone": json.dumps({m: pair[m]["first8_max_abs_error_vs_cached"]
                                                                   for m in pair}, sort_keys=True)})
    return failures


def save_query_capture(case_id: str, model: str, phase: str, arrays: dict,
                       query: dict, attention_rows: list[dict] | None = None) -> Path:
    path = output_capture_path(case_id, model, phase)
    pack = dict(arrays)
    pack["query_metadata_json"] = np.asarray(json.dumps(query, sort_keys=True))
    pack["attention_rows_json"] = np.asarray(json.dumps(attention_rows or [], sort_keys=True))
    write_npz(path, pack)
    return path


def read_capture(path: Path) -> tuple[dict, dict, list[dict]]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files
                  if key not in {"query_metadata_json", "attention_rows_json"}}
        metadata = json.loads(str(archive["query_metadata_json"].item()))
        attention_rows = (json.loads(str(archive["attention_rows_json"].item()))
                          if "attention_rows_json" in archive else [])
    return metadata, arrays, attention_rows


def run_smoke(lock: dict) -> None:
    torch, native, runtime = prepare_native_runtime(lock)
    cases_by_id = {case["case_id"]: case for case in lock["cases"]}
    case_ids = list(lock["query_cases_smoke"].values())
    selected = [cases_by_id[case_id] for case_id in case_ids]
    queries, captures, attention = capture_queries(selected, "smoke", native, torch)
    by_key = {(row["case_id"], row["backbone"]): row for row in queries}
    capture_receipts = []
    for case in selected:
        for model in MODELS:
            row = by_key[case["case_id"], model]
            path = output_capture_path(case["case_id"], model, "smoke")
            if not path.is_file():
                raise FileNotFoundError(f"Per-query smoke capture was not persisted: {path}")
            capture_receipts.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                                     "sha256": sha_file(path), "case_id": case["case_id"],
                                     "backbone": model})
    failures = first_pair_failures(queries)
    write_csv(OUT / "smoke_parity.csv", [
        {**row, "feature_metrics": json.dumps(row["feature_metrics"], sort_keys=True)} for row in queries])
    manifest = {
        "schema": "aloha_rescue_feature_trace_smoke_v1",
        "status": "failed" if failures else "passed",
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "input_lock_sha256": sha_file(OUT / "input_lock.json"),
        "smoke_case_ids": case_ids, "query_count": len(queries),
        "all_two_head_first8_parity_pass": not failures,
        "first_failures": failures,
        "runtime": runtime,
        "queries": queries,
        "capture_files": capture_receipts,
        "attention_row_count": len(attention),
        "training_performed": False, "actions_executed": False,
    }
    write_json(OUT / "smoke_manifest.json", manifest)
    print(f"[smoke] {manifest['status']}: {len(queries)} queries, "
          f"{len(failures)} pair parity failures", flush=True)
    if failures:
        raise RuntimeError("Smoke parity failed; full activation trace did not run")


def verify_smoke() -> dict:
    manifest_path = OUT / "smoke_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("status") != "passed" or not manifest.get("all_two_head_first8_parity_pass")
            or manifest.get("runner_sha256") != sha_file(Path(__file__).resolve())
            or manifest.get("input_lock_sha256") != sha_file(OUT / "input_lock.json")):
        raise ValueError("Smoke parity, runner-version, or input-lock gate failed")
    for row in manifest["capture_files"]:
        path = ROOT / row["path"]
        if not path.is_file() or sha_file(path) != row["sha256"]:
            raise ValueError(f"Smoke capture changed: {path}")
    return manifest


def action_comparison_rows(lock: dict, query_rows: list[dict], captures: dict,
                           branch_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    query_by_key = {(row["case_id"], row["backbone"]): row for row in query_rows}
    branch_by_key = {(row["case_id"], row["recipient_backbone"], row["branch_factor"]): row
                     for row in branch_rows}
    paired, stage_rows, decoder_rows = [], [], []
    case_by_id = {case["case_id"]: case for case in lock["cases"]}
    for case_id, case in case_by_id.items():
        gq, qq = query_by_key[case_id, "GR00T"], query_by_key[case_id, "Qwen"]
        if not (gq["first8_parity_pass"] and qq["first8_parity_pass"]):
            continue
        g = captures[case_id, "GR00T"]
        q = captures[case_id, "Qwen"]
        gt = g["actions_target_live"]
        qt = q["actions_target_live"]
        winner = case["local_native_winner"]
        diff, winner_minus_loser = signed_command_differences(gt, qt, winner)
        effect_values = {}
        for factor in ("arm_only", "gripper_only"):
            effect_values[f"{factor}_local_loser_rescued"] = case[f"{factor}_local_loser_rescued"]
            effect_values[f"{factor}_local_winner_lost"] = case[f"{factor}_local_winner_lost"]
            effect_values[f"{factor}_effect_class"] = case[f"{factor}_effect_class"]
        paired.append({
            "case_id": case_id, "training_seed": case["training_seed"],
            "initial_state_id": case["initial_state_id"], "reset_hash": case["reset_hash"],
            "local_native_winner_group": case["local_native_winner_group"],
            "local_native_winner": winner,
            **effect_values,
            "same_image_state_and_x0": (gq["image_sha256"] == qq["image_sha256"]
                                         and gq["state_sha256"] == qq["state_sha256"]
                                         and gq["x0_sha256"] == qq["x0_sha256"]),
            "qwen_minus_gr00t_first8_action_delta_by_dim_mean": json.dumps(diff.mean(axis=0).tolist()),
            "local_winner_minus_loser_first8_action_delta_by_dim_mean": json.dumps(
                winner_minus_loser.mean(axis=0).tolist()),
            "qwen_minus_gr00t_right_arm_joint_delta_by_dim_mean": json.dumps(diff[:, 7:13].mean(axis=0).tolist()),
            "local_winner_minus_loser_right_arm_joint_delta_by_dim_mean": json.dumps(
                winner_minus_loser[:, 7:13].mean(axis=0).tolist()),
            "qwen_minus_gr00t_right_gripper_delta_mean": float(diff[:, 13].mean()),
            "local_winner_minus_loser_right_gripper_delta_mean": float(winner_minus_loser[:, 13].mean()),
            "qwen_minus_gr00t_right_gripper_delta_by_step": json.dumps(diff[:, 13].tolist()),
            "local_winner_minus_loser_right_gripper_delta_by_step": json.dumps(winner_minus_loser[:, 13].tolist()),
            "right_arm_action_units": "configured ALOHA joint-target units (radians)",
            "right_gripper_action_units": "checkpoint-configured output units; no open/closed interpretation applied",
        })
        for model, values in (("GR00T", g), ("Qwen", q)):
            query = query_by_key[case_id, model]
            metrics = query["feature_metrics"]
            image_mask = values["image_token_mask"].astype(bool)
            valid_mask = values["valid_token_mask"].astype(bool)
            row = {
                "case_id": case_id, "training_seed": case["training_seed"],
                "initial_state_id": case["initial_state_id"], "backbone": model,
                "local_native_winner_group": case["local_native_winner_group"],
                "local_native_winner": winner,
                "pair_first8_parity_pass": True,
                **effect_values,
                "raw_layer16_image_token_rms": finite_or_empty(metrics.get("vlm_image_rms", "")),
                "raw_layer16_valid_nonimage_token_rms": finite_or_empty(metrics.get("vlm_nonimage_valid_rms", "")),
                "raw_layer16_valid_token_count": int(valid_mask.sum()),
                "raw_layer16_image_token_count": int(image_mask.sum()),
                "raw_layer16_valid_nonimage_token_count": int((valid_mask & ~image_mask).sum()),
                "raw_layer16_padding_token_count": int((~valid_mask).sum()),
                "adapter_lora_image_rms": finite_or_empty(metrics.get("lora_image_rms", "")),
                "adapter_lora_nonimage_rms": finite_or_empty(metrics.get("lora_nonimage_valid_rms", "")),
                "adapter_spatial_image_rms": finite_or_empty(metrics.get("spatial_image_rms", "")),
                "adapter_spatial_nonimage_rms": finite_or_empty(metrics.get("spatial_nonimage_valid_rms", "")),
                "adapter_context_l2": finite_or_empty(metrics.get("context_l2", "")),
                "adapter_context_rms": finite_or_empty(metrics.get("context_rms", "")),
                "decoder_condition_l2": finite_or_empty(metrics.get("condition_l2", "")),
                "decoder_condition_rms": finite_or_empty(metrics.get("condition_rms", "")),
                "live_first8_command_parity_max_abs_error": query["first8_max_abs_error_vs_cached"],
                "same_image_state_x0_hashes": True,
            }
            # Normalize each head's stage scale by its own layer-16 input scale;
            # no cross-backbone vector cosine or coordinate-wise MSE is used.
            token_image_rms = row["raw_layer16_image_token_rms"]
            token_nonimage_rms = row["raw_layer16_valid_nonimage_token_rms"]
            row["lora_image_to_layer16_image_rms_ratio"] = (
                row["adapter_lora_image_rms"] / token_image_rms
                if token_image_rms not in ("", 0) and row["adapter_lora_image_rms"] != "" else "")
            row["spatial_image_to_layer16_image_rms_ratio"] = (
                row["adapter_spatial_image_rms"] / token_image_rms
                if token_image_rms not in ("", 0) and row["adapter_spatial_image_rms"] != "" else "")
            row["lora_nonimage_to_layer16_nonimage_rms_ratio"] = (
                row["adapter_lora_nonimage_rms"] / token_nonimage_rms
                if token_nonimage_rms not in ("", 0) and row["adapter_lora_nonimage_rms"] != "" else "")
            stage_rows.append(row)
            for key, activation in values.items():
                if not key.startswith("decoder_block_"):
                    continue
                block_index = key.removeprefix("decoder_block_")
                for flow_step, state in enumerate(activation):
                    decoder_rows.append({
                        "case_id": case_id, "training_seed": case["training_seed"],
                        "local_native_winner_group": case["local_native_winner_group"],
                        "backbone": model, "block_index": int(block_index),
                        "flow_step_index_zero_based": flow_step,
                        "flow_fraction": flow_step / max(int(activation.shape[0]), 1),
                        "activation_rms": float(np.sqrt(np.mean(np.asarray(state, np.float64) ** 2))),
                        **effect_values,
                    })
    return paired, stage_rows, decoder_rows


def summarize_action_deltas(paired: list[dict]) -> list[dict]:
    grouped = {}
    for row in paired:
        for factor in ("arm_only", "gripper_only"):
            key = (factor, row["local_native_winner_group"], row[f"{factor}_effect_class"])
            grouped.setdefault(key, []).append(row)
    rows = []
    for (factor, winner_group, effect_class), cases in sorted(grouped.items()):
        arm = np.asarray([json.loads(case["local_winner_minus_loser_right_arm_joint_delta_by_dim_mean"])
                          for case in cases], dtype=np.float64)
        grip = np.asarray([case["local_winner_minus_loser_right_gripper_delta_mean"]
                           for case in cases], dtype=np.float64)
        rows.append({
            "component_factor": factor, "local_native_winner_group": winner_group,
            "swap_effect_class": effect_class, "seed_reset_case_count": len(cases),
            "unique_physical_reset_hash_count": len({c["reset_hash"] for c in cases}),
            "median_local_winner_minus_loser_right_arm_delta_by_joint": json.dumps(
                np.median(arm, axis=0).tolist()),
            "median_local_winner_minus_loser_right_gripper_delta": float(np.median(grip)),
            "mean_local_winner_minus_loser_right_gripper_delta": float(np.mean(grip)),
            "interpretation": "descriptive signed target difference; no causal feature attribution",
        })
    return rows


def execute_full(lock: dict) -> None:
    smoke = verify_smoke()
    if any(path.name != "input_lock.json" and path.name not in {
            "smoke_parity.csv", "smoke_manifest.json", "captures"} for path in OUT.iterdir()):
        raise FileExistsError("Refusing to overwrite existing feature-trace final outputs")
    torch, native, runtime = prepare_native_runtime(lock)
    cases = lock["cases"]
    smoke_ids = set(smoke["smoke_case_ids"])
    remaining = [case for case in cases if case["case_id"] not in smoke_ids]
    queries, captures, attention_rows = capture_queries(remaining, "full", native, torch)
    for case in cases:
        if case["case_id"] in smoke_ids:
            for model in MODELS:
                q, arrays, _ = read_capture(output_capture_path(case["case_id"], model, "smoke"))
                queries.append(q)
                captures[case["case_id"], model] = arrays
    queries.sort(key=lambda row: (row["case_id"], row["backbone"]))
    failures = first_pair_failures(queries)
    failure_ids = {row["case_id"] for row in failures}
    # Do not carry feature tensors from a case whose two native queries fail parity.
    for case_id in failure_ids:
        for model in MODELS:
            captures.pop((case_id, model), None)
            for phase in ("smoke", "full"):
                path = output_capture_path(case_id, model, phase)
                if path.is_file():
                    path.unlink()
    accepted_queries = [row for row in queries if row["case_id"] not in failure_ids]
    accepted_cases = [case for case in cases if case["case_id"] not in failure_ids]
    case_to_effects = {case["case_id"]: case for case in cases}
    # Add component-swap outcome labels to model-specific parity receipts.
    for row in queries:
        row.update({key: value for key, value in case_to_effects[row["case_id"]].items()
                    if key.endswith(("_effect_class", "_local_loser_rescued", "_local_winner_lost", "_reciprocal_transfer"))})
    paired_rows, magnitude_rows, decoder_rows = action_comparison_rows(
        lock, accepted_queries, captures,
        read_csv(PARENT / "branch_summary.csv"))
    action_summary = summarize_action_deltas(paired_rows)

    # Keep only parity-qualified cases in the combined raw feature archive.
    archive = {}
    for case in accepted_cases:
        for model in MODELS:
            for name, value in captures[case["case_id"], model].items():
                archive[f"{case['case_id']}__{model}__{name}"] = value
    write_npz(OUT / "raw_layer16_adapter_decoder_and_actions.npz", archive)
    write_csv(OUT / "query_parity.csv", [
        {**row, "feature_metrics": json.dumps(row["feature_metrics"], sort_keys=True)} for row in queries])
    write_csv(OUT / "feature_stage_magnitudes.csv", magnitude_rows)
    write_csv(OUT / "decoder_activation_trace.csv", decoder_rows)
    write_csv(OUT / "paired_action_differences.csv", paired_rows)
    write_csv(OUT / "action_delta_by_swap_outcome.csv", action_summary)
    if attention_rows:
        write_csv(OUT / "attention_summary.csv", attention_rows)
    readme = build_readme(lock, runtime, smoke, queries, paired_rows, action_summary, failures)
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    output_names = ["query_parity.csv", "feature_stage_magnitudes.csv", "decoder_activation_trace.csv",
                    "paired_action_differences.csv", "action_delta_by_swap_outcome.csv",
                    "raw_layer16_adapter_decoder_and_actions.npz", "README.md"]
    if attention_rows:
        output_names.append("attention_summary.csv")
    manifest = {
        "schema": "aloha_rescue_feature_trace_v1", "status": "complete",
        "runner_sha256": sha_file(Path(__file__).resolve()),
        "input_lock_sha256": sha_file(OUT / "input_lock.json"),
        "parent_command_swap_manifest_sha256": lock["parent_run_manifest_sha256"],
        "query_count": len(queries), "expected_query_count": 58,
        "first8_parity_pass_query_count": sum(bool(row["first8_parity_pass"]) for row in queries),
        "full16_parity_pass_query_count": sum(bool(row["full16_parity_pass"]) for row in queries),
        "paired_case_count_used_for_activation_analysis": len(paired_rows),
        "parity_failed_case_count_omitted": len(failures),
        "parity_failures": failures,
        "first_failing_query": next(({
            "case_id": row["case_id"], "backbone": row["backbone"],
            "first8_max_abs_error_vs_cached": row["first8_max_abs_error_vs_cached"],
            "tolerance": TOLERANCE,
        } for row in queries if not row["first8_parity_pass"]), None),
        "smoke_case_ids": smoke["smoke_case_ids"],
        "smoke_manifest_sha256": sha_file(OUT / "smoke_manifest.json"),
        "local_native_winner_group_counts_in_eligible_analysis": {
            group: sum(row["local_native_winner_group"] == group for row in paired_rows)
            for group in ("GR00T only", "Qwen only")},
        "unique_physical_reset_hash_count_in_eligible_analysis": len({row["reset_hash"] for row in paired_rows}),
        "model_inference_queries_are_offline_same_input_only": True,
        "training_performed": False, "predicted_actions_executed": False,
        "noise_recomputed": False, "raw_cross_model_vector_cosine_or_mse_used": False,
        "summary_outputs": {name: {"sha256": sha_file(OUT / name),
                                    "size_bytes": (OUT / name).stat().st_size}
                            for name in output_names},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, **runtime},
    }
    write_json(OUT / "run_manifest.json", manifest)
    print(f"[complete] {len(paired_rows)}/{len(cases)} paired cases eligible; "
          f"first-eight parity {manifest['first8_parity_pass_query_count']}/{len(queries)}", flush=True)


def build_readme(lock: dict, runtime: dict, smoke: dict, queries: list[dict],
                 paired_rows: list[dict], action_summary: list[dict], failures: list[dict]) -> str:
    groups = lock["local_native_winner_group_counts"]
    lines = [
        "# ALOHA same-input frozen-head feature trace", "",
        "This probe re-queries GR00T and Qwen at the exact archived component-swap fork for each of the 29 native S10 disagreements. Each case uses the same saved RGB image, robot state, fixed instruction, and archived shared x0 for both models. Predicted actions are never executed; there is no training or rollout.", "",
        "## Parity gate", "",
        f"Smoke cases covered both local winner directions ({smoke['smoke_case_ids'][0]} and {smoke['smoke_case_ids'][1]}), with four head queries. All smoke first-eight target commands matched their cached prediction within {TOLERANCE:g}.", "",
        f"The full run made {len(queries)} model queries. A case contributes activations and signed action comparisons only when both heads reproduce their cached first eight action targets within tolerance. {len(paired_rows)} cases passed as pairs; {len(failures)} were omitted after parity failure.", "",
        "The exact per-case population remains 29 seed-reset cases / 27 physical reset hashes: 20 GR00T-only and 9 Qwen-only local native winners. These are selected discordances, not a representative benchmark sample.", "",
        "## What the tables show", "",
        "`feature_stage_magnitudes.csv` reports each head's own layer-16 and adapter/decoder activation magnitudes on the same observation. The values are within-head scale summaries; raw cross-model cosine or element-wise error is not used because the frozen representations may use different coordinate bases.", "",
        "`paired_action_differences.csv` gives signed first-eight target differences (Qwen minus GR00T and local winner minus loser) for each eligible case. It also joins whether arm-only or gripper-only command replacement rescued the local loser or caused a loss for the local winner. `action_delta_by_swap_outcome.csv` summarizes those signed differences by the observed component-swap outcome class.", "",
        "The combined NPZ stores exact layer-16 tokens, input IDs and token masks, adapter outputs, condition vectors, per-flow-step decoder-block activations, cached shared x0, and live/cached action chunks. Raw bfloat16 layer-16 values are saved as uint16 bit patterns when applicable, alongside float32 views for analysis.", "",
        "## Interpretation limit", "",
        "These are descriptive same-input probes. They can show how the two heads transform and use their own features at selected forks, and whether signed target differences align with component-swap outcomes in this selected set. They do not establish that a layer-16 feature caused a successful pickup. Any failed-parity case is excluded from activation analysis.", "",
        "No causal activation intervention is performed in this run.", "",
        "## Reproduction", "",
        "Run `python scripts/analysis/run_aloha_rescue_feature_trace.py --preflight`, then `--smoke`, then `--run` in the existing `vla` environment. The smoke stage must pass for one GR00T-only and one Qwen-only case before the remaining cases are queried.", "",
        "See `input_lock.json`, `smoke_manifest.json`, and `run_manifest.json` for source hashes, exact query parity, runtime, and omissions.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        lock = build_input_lock()
        OUT.mkdir(parents=True, exist_ok=True)
        lock_path = OUT / "input_lock.json"
        if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise FileExistsError("Existing feature-trace lock differs from current source artifacts")
        if any(path.name != "input_lock.json" for path in OUT.iterdir()):
            raise FileExistsError("Preflight refuses to mix with existing feature-trace outputs")
        write_json(lock_path, lock)
        print(f"locked {lock['seed_reset_case_count']} cases; smoke IDs: {lock['query_cases_smoke']}", flush=True)
    else:
        lock = verify_input_lock()
        if args.smoke:
            if (OUT / "smoke_manifest.json").is_file():
                raise FileExistsError("Smoke has already run; inspect smoke_manifest.json")
            run_smoke(lock)
        else:
            execute_full(lock)


if __name__ == "__main__":
    main()
