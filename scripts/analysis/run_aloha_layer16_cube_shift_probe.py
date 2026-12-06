"""Run the evaluator-gated VLM/adapter/decoder cube-shift probe.

The only executable actions are predicted and mapped through offline FK. This
script never steps a predicted action and never trains or updates parameters.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs/analysis/aloha_layer16_cube_shift_probe"
RESULTS = OUT / "inference_results_v5"
RAW_VLM_SOURCE = OUT / "inference_results_v1"
RUNNER_LOCK_PATH = OUT / "inference_runner_lock_v5.json"
RUNNER_LOCK_GENERATOR = ROOT / "scripts/analysis/freeze_aloha_layer16_runner_lock.py"
CONDITIONS = ("native", "repeat", "toward", "away", "nuisance_toward", "nuisance_away")
BACKBONES = {"GR00T": "exp05", "Qwen": "exp06"}
SEEDS = (3, 4, 5)
EPOCHS = (25, 125, 250)
TASK_TEXT = "Pick up the cube with the right arm and transfer it to the left arm."


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    header = json.dumps((array.shape, array.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def tensor_hash(value, torch) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps((tuple(tensor.shape), str(tensor.dtype)),
                        separators=(",", ":")).encode()
    raw = tensor.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header + raw).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_run_manifest(results_dir: Path, status: str, metadata: dict) -> dict:
    """Hash current artifacts and write the common run-manifest schema."""
    files = {}
    for path in sorted(results_dir.iterdir()):
        if path.is_file() and path.name != "run_manifest.json":
            files[path.name] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest = {"status": status, **metadata, "files": files}
    write_json(results_dir / "run_manifest.json", manifest)
    return manifest


def finalize_run_manifest(results_dir: Path, status: str, metadata: dict) -> dict:
    """Write final status first, then hash it with the rest of the outputs."""
    write_json(results_dir / "run_status.json", {"status": status, **metadata})
    manifest = write_run_manifest(results_dir, status, metadata)
    status_record = manifest["files"]["run_status.json"]
    status_path = results_dir / "run_status.json"
    if (status_record["size_bytes"] != status_path.stat().st_size
            or status_record["sha256"] != sha256_file(status_path)):
        raise RuntimeError("Final run-status hash differs from its manifest record")
    return manifest


def metric(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    diff = b - a
    na, nb, nd = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(diff))
    cosine = float(np.dot(a, b) / max(na * nb, 1e-12))
    return {
        "relative_l2": nd / max(na, 1e-12), "mean_abs_delta": float(np.mean(np.abs(diff))),
        "cosine": cosine, "delta_l2": nd,
    }


def verify_runner_lock() -> dict:
    """Fail closed unless the separately reviewed inference runner lock matches."""
    if not RUNNER_LOCK_PATH.is_file():
        raise RuntimeError("Missing separately reviewed inference_runner_lock_v5.json")
    runner_lock = json.loads(RUNNER_LOCK_PATH.read_text(encoding="utf-8"))
    if runner_lock.get("status") != "frozen_pending_evaluator_review":
        raise RuntimeError("Runner lock status is unexpected or inference was already marked")
    for relpath, expected in runner_lock["pinned_files"].items():
        path = ROOT / relpath
        if not path.is_file() or path.stat().st_size != expected["size_bytes"] or sha256_file(path) != expected["sha256"]:
            raise RuntimeError(f"Runner lock source/input changed: {relpath}")
    protocol_sha = sha256_file(OUT / "protocol_lock.json")
    if protocol_sha != runner_lock["protocol_lock_sha256"]:
        raise RuntimeError("Runner lock does not match the reviewed CPU protocol lock")
    if runner_lock.get("runner", {}).get("path") != Path(__file__).resolve().relative_to(ROOT).as_posix():
        raise RuntimeError("Runner lock points at a different inference producer")
    if runner_lock.get("results_path") != RESULTS.relative_to(ROOT).as_posix():
        raise RuntimeError("Runner output directory differs from the reviewed runner lock")
    return runner_lock


def load_raw_vlm_reuse(observations: dict, runner_lock: dict) -> tuple[dict, list[dict], dict, dict]:
    """Load and validate the complete raw-feature pass from the prior lock-bound run."""
    reuse = runner_lock["raw_vlm_reuse"]
    receipt_path = ROOT / reuse["receipt_path"]
    if sha256_file(receipt_path) != reuse["receipt_sha256"]:
        raise RuntimeError("Raw VLM reuse receipt changed")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("status") != "raw_vlm_pass_verified_reusable"
            or receipt.get("first_run_lock_sha256") != reuse["raw_source_lock_sha256"]
            or receipt.get("verified", {}).get("unique_raw_condition_rows") != 72
            or receipt.get("verified", {}).get("unique_tensor_arrays") != 360):
        raise RuntimeError("Raw VLM reuse receipt does not match runner-lock claims")
    archive_path = RAW_VLM_SOURCE / "raw_layer16_features.npz"
    rows_path = RAW_VLM_SOURCE / "raw_layer16_rows.csv"
    reuse_files = runner_lock["raw_vlm_reuse"]["files"]
    for name, path in (("raw_layer16_features.npz", archive_path),
                       ("raw_layer16_rows.csv", rows_path)):
        expected = reuse_files[name]
        if path.stat().st_size != expected["size_bytes"] or sha256_file(path) != expected["sha256"]:
            raise RuntimeError(f"Raw VLM reuse artifact changed: {name}")
    rows = list(csv.DictReader(rows_path.open(newline="", encoding="utf-8")))
    expected = {(case, condition, backbone)
                for case in observations for condition in CONDITIONS for backbone in BACKBONES}
    actual = {(row["case_id"], row["condition"], row["backbone"]) for row in rows}
    if len(rows) != 72 or actual != expected:
        raise RuntimeError("Raw VLM reuse rows are incomplete or duplicated")

    fields = ("model_type", "vision_model_type", "spatial_merge_size", "image_grid_thw",
              "image_token_count", "do_center_crop", "model_input_width", "model_input_height",
              "post_merge_grid_height", "post_merge_grid_width", "spatial_mapping_status",
              "spatial_mapping_reason", "expected_image_token_count",
              "processor_grid_to_input_aspect_relative_error")
    int_fields = {"spatial_merge_size", "image_token_count", "model_input_width", "model_input_height",
                  "post_merge_grid_height", "post_merge_grid_width", "expected_image_token_count"}
    float_fields = {"processor_grid_to_input_aspect_relative_error"}
    features, grids = {}, {}
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
    expected_array_keys = {
        f"{suffix}__{backbone}__{case}__{condition}"
        for suffix in ("tokens", "image_mask", "valid_mask", "input_ids", "attention_mask")
        for case, condition, backbone in expected
    }
    if len(arrays) != 360 or set(arrays) != expected_array_keys:
        raise RuntimeError("Raw VLM archive does not contain the exact 72×5 array matrix")

    for row in rows:
        case, condition, backbone = row["case_id"], row["condition"], row["backbone"]
        meta = observations[case]
        if row["reset_state_sha256"] != meta["reset_state_sha256"]:
            raise RuntimeError(f"Raw VLM row reset hash differs: {case}/{backbone}/{condition}")
        key = (case, condition, backbone)
        item = {}
        for suffix in ("tokens", "image_mask", "valid_mask", "input_ids", "attention_mask"):
            value = arrays[f"{suffix}__{backbone}__{case}__{condition}"]
            item[suffix] = value
        if item["tokens"].shape != (96, 2048) or item["tokens"].dtype != np.float32:
            raise RuntimeError(f"Unexpected raw layer-16 tensor: {key}")
        for suffix in ("image_mask", "valid_mask"):
            if item[suffix].shape != (96,) or item[suffix].dtype != np.uint8:
                raise RuntimeError(f"Unexpected raw token mask: {key}/{suffix}")
        if not np.all(np.isin(item["image_mask"], (0, 1))) or not np.all(np.isin(item["valid_mask"], (0, 1))):
            raise RuntimeError(f"Nonbinary raw token mask: {key}")
        item["image_mask"] = item["image_mask"].astype(bool)
        item["valid_mask"] = item["valid_mask"].astype(bool)
        if np.any(item["image_mask"] & ~item["valid_mask"]):
            raise RuntimeError(f"Image-token mask overlaps padding: {key}")
        image_count = int(np.count_nonzero(item["image_mask"] & item["valid_mask"]))
        if image_count != int(row["image_token_count"]):
            raise RuntimeError(f"Raw image-token count differs from row metadata: {key}")
        if array_hash(item["tokens"]) != row["layer16_feature_sha256"]:
            raise RuntimeError(f"Raw layer-16 feature hash differs: {key}")
        if array_hash(item["input_ids"]) != row["input_ids_sha256"]:
            raise RuntimeError(f"Raw input_ids hash differs: {key}")
        if array_hash(item["attention_mask"]) != row["attention_mask_sha256"]:
            raise RuntimeError(f"Raw attention_mask hash differs: {key}")

        grid_info = {}
        for field in fields:
            value = row.get(field, "")
            if value == "":
                grid_info[field] = None
            elif field in int_fields:
                grid_info[field] = int(value)
            elif field in float_fields:
                grid_info[field] = float(value)
            elif field == "image_grid_thw":
                grid_info[field] = ast.literal_eval(value)
            elif field == "do_center_crop":
                grid_info[field] = value.lower() == "true"
            else:
                grid_info[field] = value
        item["grid_info"] = grid_info
        item["processor_hashes"] = {"pixel_values": row["pixel_values_sha256"]}
        item["pixel_values"] = None
        features[key] = item
        if condition == "native":
            grids[(case, backbone)] = grid_info

    for case in observations:
        for backbone in BACKBONES:
            base, repeat = features[(case, "native", backbone)], features[(case, "repeat", backbone)]
            for field in ("tokens", "image_mask", "valid_mask", "input_ids", "attention_mask"):
                if not np.array_equal(base[field], repeat[field]):
                    raise RuntimeError(f"Saved VLM repeat is not bitwise equal: {case}/{backbone}/{field}")
    return features, rows, grids, arrays


def locked_inputs():
    runner_lock = verify_runner_lock()
    lock_path = OUT / "protocol_lock.json"
    preflight_path = OUT / "cpu_preflight_manifest.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if sha256_file(lock_path) != preflight["protocol_lock_sha256"]:
        raise RuntimeError("CPU preflight manifest does not pin the current protocol lock")
    if lock.get("inference_status") != {
            "run": False, "gpu_slot_approved": False,
            "training_performed": False, "predicted_actions_executed": False}:
        raise RuntimeError("Unexpected inference/training status in frozen lock")

    for relpath, meta in lock["source_hashes"].items():
        path = ROOT / relpath
        if not path.is_file() or path.stat().st_size != meta["size_bytes"] or sha256_file(path) != meta["sha256"]:
            raise RuntimeError(f"Pinned source changed: {relpath}")
    for asset, expected in lock["pretrained_vlm_and_processor_asset_hashes"].items():
        path = Path(asset)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Pinned VLM/processor asset changed: {asset}")
    for meta in lock["inference_design"]["checkpoint_hashes"].values():
        path = ROOT / meta["path"]
        if not path.is_file() or path.stat().st_size != meta["size_bytes"] or sha256_file(path) != meta["sha256"]:
            raise RuntimeError(f"Pinned trained checkpoint changed: {meta['path']}")

    for key in ("reset_observations", "model_input_images", "noise_archive",
                "render_input_index", "raw_render_index", "reset_capture_manifest", "contact_sheet"):
        meta = lock["inputs"][key]
        path = ROOT / meta["path"]
        if not path.is_file() or path.stat().st_size != meta["size_bytes"] or sha256_file(path) != meta["sha256"]:
            raise RuntimeError(f"Locked CPU input changed: {key}")

    # The existing pre-contact lock inventories the full installed HF overlay
    # and its Python source tree; reuse its validator before any VLM is loaded.
    import scripts.analysis.probe_aloha_precontact_action as prior_probe
    prior_probe.locked_inputs_for_inference()

    with np.load(OUT / "source_observations.npz", allow_pickle=False) as archive:
        source = {name: np.asarray(archive[name]).copy() for name in archive.files}
    with np.load(OUT / "model_input_images.npz", allow_pickle=False) as archive:
        model_images = {name: np.asarray(archive[name]).copy() for name in archive.files}
    with np.load(OUT / "flow_noise.npz", allow_pickle=False) as archive:
        noises = {name.removeprefix("noise_"): np.asarray(archive[name]).copy()
                  for name in archive.files}

    reset_rows = json.loads((OUT / "reset_capture_manifest.json").read_text(encoding="utf-8"))
    observations = reset_rows["observations"]
    if len(observations) != 6 or len({row["reset_state_sha256"] for row in observations.values()}) != 6:
        raise RuntimeError("Locked cohort must have six unique physical reset hashes")
    if len(noises) != 6 or set(noises) != set(observations):
        raise RuntimeError("Locked common-noise inputs do not match reset set")
    if any(noise.shape != (16, 14) or noise.dtype != np.float32 for noise in noises.values()):
        raise RuntimeError("Unexpected x0 noise shape/dtype")
    locked_cases = {row["case_id"]: row for row in runner_lock["cohort"]["rows"]}
    if set(locked_cases) != set(observations):
        raise RuntimeError("Runner lock reset cases differ from captured observations")
    for case, meta in observations.items():
        locked = locked_cases[case]
        if (locked["reset_state_sha256"] != meta["reset_state_sha256"]
                or locked["reset_image_sha256"] != meta["reset_image_sha256"]
                or locked["actions_before_observation"] != 0):
            raise RuntimeError(f"Runner lock reset identity/phase mismatch: {case}")
        noise_meta = locked["x0_noise"]
        if (noise_meta["shape"] != [16, 14] or noise_meta["dtype"] != noises[case].dtype.str
                or noise_meta["array_sha256"] != array_hash(noises[case])):
            raise RuntimeError(f"Runner lock common x0 tensor mismatch: {case}")
    input_rows = list(csv.DictReader((OUT / "render_inputs.csv").open(newline="", encoding="utf-8")))
    if len(input_rows) != 36:
        raise RuntimeError("Expected 6 resets × 6 conditions in render input index")
    if {(row["case_id"], row["condition"]) for row in input_rows} != {
            (case, condition) for case in observations for condition in CONDITIONS}:
        raise RuntimeError("Render condition matrix is incomplete or duplicated")
    if {row["condition"] for row in input_rows} != set(CONDITIONS):
        raise RuntimeError("Unexpected controlled render condition list")
    for row in input_rows:
        case, condition = row["case_id"], row["condition"]
        image = model_images[f"{condition}_{case}"]
        if array_hash(image) != row["model_input_sha256"]:
            raise RuntimeError(f"Model-input NPZ/CSV hash mismatch: {case}/{condition}")
        path = ROOT / row["model_input_path"]
        if not path.is_file() or sha256_file(path) != row["png_sha256"]:
            raise RuntimeError(f"Model-input PNG changed: {case}/{condition}")
    for case, meta in observations.items():
        for suffix in ("image", "state", "qpos", "qvel", "integration_state"):
            if f"{case}_{suffix}" not in source:
                raise RuntimeError(f"Missing source reset array: {case}/{suffix}")
        if array_hash(source[f"{case}_image"]) != meta["image_array_sha256"]:
            raise RuntimeError(f"Reset image differs from capture lock: {case}")
        if array_hash(source[f"{case}_integration_state"]) != meta["integration_state_sha256"]:
            raise RuntimeError(f"Reset integration state differs from capture lock: {case}")
    return lock, observations, source, model_images, noises, runner_lock


def processor_grid(model, inputs, image_token_count: int, width: int, height: int) -> dict:
    cfg = model.vlm.config
    vision = getattr(cfg, "vision_config", cfg)
    merge = getattr(vision, "spatial_merge_size", None)
    grid_tensor = inputs.get("image_grid_thw")
    grid = [] if grid_tensor is None else grid_tensor.detach().cpu().numpy().reshape(-1).astype(int).tolist()
    processor = getattr(model, "processor", None)
    image_processor = getattr(processor, "image_processor", None)
    center_crop = bool(getattr(image_processor, "do_center_crop", False)) if image_processor else False
    info = {
        "model_type": getattr(cfg, "model_type", None),
        "vision_model_type": getattr(vision, "model_type", None),
        "spatial_merge_size": None if merge is None else int(merge),
        "image_grid_thw": grid,
        "image_token_count": int(image_token_count),
        "do_center_crop": center_crop,
        "model_input_width": width, "model_input_height": height,
        "post_merge_grid_height": None, "post_merge_grid_width": None,
        "spatial_mapping_status": "unavailable",
        "spatial_mapping_reason": "missing grid/merge metadata",
    }
    if merge is None or len(grid) != 3:
        return info
    frames, grid_h, grid_w = grid
    merge = int(merge)
    if frames != 1 or merge < 1 or grid_h % merge or grid_w % merge:
        info["spatial_mapping_reason"] = "image grid is not one frame or not divisible by spatial merge size"
        return info
    post_h, post_w = grid_h // merge, grid_w // merge
    expected = frames * grid_h * grid_w // (merge * merge)
    info.update({"post_merge_grid_height": post_h, "post_merge_grid_width": post_w,
                 "expected_image_token_count": expected})
    if expected != image_token_count:
        info["spatial_mapping_reason"] = "post-merge grid count does not equal valid image-token count"
        return info
    if center_crop:
        info["spatial_mapping_reason"] = "processor center-crops; direct source-pixel mapping is not pinned"
        return info
    grid_aspect = post_w / post_h
    input_aspect = width / height
    aspect_error = abs(grid_aspect / input_aspect - 1.0)
    info["processor_grid_to_input_aspect_relative_error"] = aspect_error
    if aspect_error > 0.20:
        info["spatial_mapping_reason"] = "processor grid aspect differs by more than locked 20% tolerance"
        return info
    info.update({"spatial_mapping_status": "verified_postmerge_row_major",
                 "spatial_mapping_reason": "one image grid, exact post-merge token count, no center crop, aspect within lock"})
    return info


def save_vlm_features(lock, observations, model_images, device, torch) -> tuple[dict, list[dict], dict]:
    from configs.registry import get_config
    from experiment_protocol import checkpoint_config
    from models.vla import VLAModel

    features = {}
    raw_arrays = {}
    rows = []
    grids = {}
    condition_rows = [(case, condition) for case in sorted(observations) for condition in CONDITIONS]
    output_dir = RESULTS
    for backbone, exp in BACKBONES.items():
        anchor = lock["inference_design"]["checkpoint_hashes"][f"{backbone}_seed_3_epoch_250"]
        checkpoint = torch.load(ROOT / anchor["path"], map_location="cpu", weights_only=False)
        cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                verify_live_encoder=False)
        if tuple(cfg.vlm_extract_layers) != (16,):
            raise RuntimeError(f"Expected adapter-input layer 16 for {backbone}")
        if cfg.task_text != TASK_TEXT or cfg.action_dim != 14 or cfg.state_dim != 14:
            raise RuntimeError(f"Unexpected input/action configuration for {backbone}")
        vlm = VLAModel(cfg).to(device).eval()
        vlm.vlm.to(device).eval()
        torch.cuda.empty_cache()
        for case, condition in condition_rows:
            img = Image.fromarray(model_images[f"{condition}_{case}"]).convert("RGB")
            inputs = vlm.build_vlm_inputs([img], [TASK_TEXT], device)
            with torch.inference_mode():
                tokens_t, image_mask_t = vlm.encode_vlm(inputs)
            tokens = tokens_t.detach().float().cpu().numpy()[0]
            image_mask = image_mask_t.detach().cpu().numpy()[0].astype(bool)
            attention = inputs.get("attention_mask")
            if attention is None:
                valid_mask = np.ones(len(tokens), dtype=bool)
            else:
                attn = attention.detach().cpu().numpy()[0].astype(bool)
                valid_mask = np.zeros(len(tokens), dtype=bool)
                valid_mask[:len(attn)] = attn
            if tokens.ndim != 2 or tokens.shape[1] != 2048 or len(image_mask) != len(tokens):
                raise RuntimeError(f"Unexpected layer-16 output shape: {backbone}/{case}/{condition}/{tokens.shape}")
            if np.any(image_mask & ~valid_mask):
                raise RuntimeError(f"Image mask overlaps processor padding: {backbone}/{case}/{condition}")
            image_count = int(np.count_nonzero(image_mask & valid_mask))
            grid_info = processor_grid(vlm, inputs, image_count,
                                       int(lock["intervention"]["model_input_resolution"][0]),
                                       int(lock["intervention"]["model_input_resolution"][1]))
            tensor_hashes = {key: tensor_hash(value, torch)
                             for key, value in inputs.items() if torch.is_tensor(value)}
            pixel_hash = tensor_hashes.get("pixel_values", "")
            key = (case, condition, backbone)
            features[key] = {
                "tokens": tokens, "image_mask": image_mask, "valid_mask": valid_mask,
                "input_ids": inputs["input_ids"].detach().cpu().numpy()[0],
                "attention_mask": (np.ones_like(inputs["input_ids"].detach().cpu().numpy()[0], dtype=np.uint8)
                                   if attention is None else attention.detach().cpu().numpy()[0].astype(np.uint8)),
                "pixel_values": inputs.get("pixel_values").detach().cpu().numpy()
                    if torch.is_tensor(inputs.get("pixel_values")) else None,
                "grid_info": grid_info, "processor_hashes": tensor_hashes,
            }
            for suffix, value in (("tokens", tokens), ("image_mask", image_mask.astype(np.uint8)),
                                  ("valid_mask", valid_mask.astype(np.uint8)),
                                  ("input_ids", features[key]["input_ids"]),
                                  ("attention_mask", features[key]["attention_mask"])):
                raw_arrays[f"{suffix}__{backbone}__{case}__{condition}"] = value
            if condition == "native":
                grids[(case, backbone)] = grid_info
            rows.append({
                "case_id": case, "initial_state_id": observations[case]["initial_state_id"],
                "reset_state_sha256": observations[case]["reset_state_sha256"],
                "backbone": backbone, "condition": condition,
                "layer_read": "adapter-input layer 16; project production extraction including final-norm correction when required",
                "layer16_feature_sha256": array_hash(tokens),
                "input_ids_sha256": array_hash(features[key]["input_ids"]),
                "attention_mask_sha256": array_hash(features[key]["attention_mask"]),
                "pixel_values_sha256": pixel_hash,
                "processor_tensor_hashes": json.dumps(tensor_hashes, sort_keys=True),
                **grid_info,
            })
            del tokens_t, image_mask_t, inputs
        del vlm
        torch.cuda.empty_cache()
    np.savez_compressed(output_dir / "raw_layer16_features.npz", **raw_arrays)
    return features, rows, grids


def feature_effects(features: dict, observations: dict, grids: dict) -> tuple[list[dict], list[dict]]:
    effects, spatial_rows = [], []
    for case, meta in observations.items():
        render = meta["controlled_render"]
        shift = render["shift_metrics"]
        toward_xy = np.asarray(shift["toward"]["cube_center_after_model_xy"], dtype=np.float64)
        away_xy = np.asarray(shift["away"]["cube_center_after_model_xy"], dtype=np.float64)
        expected = toward_xy - away_xy
        for backbone in BACKBONES:
            base = features[(case, "native", backbone)]
            image_idx = np.flatnonzero(base["image_mask"] & base["valid_mask"])
            text_idx = np.flatnonzero(~base["image_mask"] & base["valid_mask"])
            grid_info = grids[(case, backbone)]
            row_map = None
            if grid_info["spatial_mapping_status"] == "verified_postmerge_row_major":
                gh, gw = grid_info["post_merge_grid_height"], grid_info["post_merge_grid_width"]
                width, height = (grid_info["model_input_width"], grid_info["model_input_height"])
                yy, xx = np.meshgrid((np.arange(gh) + 0.5) * height / gh,
                                     (np.arange(gw) + 0.5) * width / gw, indexing="ij")
                row_map = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
                if len(row_map) != len(image_idx):
                    row_map = None
            delta_norm = {}
            for condition in CONDITIONS:
                item = features[(case, condition, backbone)]
                if len(item["image_mask"]) != len(base["image_mask"]) or not np.array_equal(
                        item["image_mask"], base["image_mask"]) or not np.array_equal(
                        item["valid_mask"], base["valid_mask"]):
                    raise RuntimeError(f"Processor image/token mask changed across variants: {case}/{backbone}/{condition}")
                current_img = item["tokens"][image_idx]
                base_img = base["tokens"][image_idx]
                m = metric(base_img, current_img)
                current_text = item["tokens"][text_idx]
                base_text = base["tokens"][text_idx]
                tm = metric(base_text, current_text) if len(text_idx) else {
                    "relative_l2": np.nan, "mean_abs_delta": np.nan, "cosine": np.nan, "delta_l2": np.nan}
                effects.append({
                    "case_id": case, "initial_state_id": meta["initial_state_id"],
                    "reset_state_sha256": meta["reset_state_sha256"],
                    "backbone": backbone, "condition": condition,
                    "image_token_count": len(image_idx), "nonimage_token_count": len(text_idx),
                    "image_relative_l2_vs_native": m["relative_l2"],
                    "image_mean_abs_delta": m["mean_abs_delta"],
                    "image_cosine_to_native": m["cosine"],
                    "text_relative_l2_vs_native": tm["relative_l2"],
                    "pixel_values_sha256": item["processor_hashes"].get("pixel_values", ""),
                    "grid_mapping_status": grid_info["spatial_mapping_status"],
                })
                if condition in ("toward", "away"):
                    d = current_img.astype(np.float32) - base_img.astype(np.float32)
                    delta_norm[condition] = np.linalg.norm(d, axis=1)
                    if row_map is not None and float(delta_norm[condition].sum()) > 0:
                        weights = delta_norm[condition]
                        centroid = (row_map * weights[:, None]).sum(axis=0) / weights.sum()
                        moved_center = toward_xy if condition == "toward" else away_xy
                        swept_centers = [np.asarray(shift[k]["cube_center_before_model_xy"])
                                         for k in ("toward", "away")] + [toward_xy, away_xy]
                        radius = np.asarray([width / gw, height / gh]) * 1.5
                        local = np.zeros(len(row_map), dtype=bool)
                        for center in swept_centers:
                            local |= np.all(np.abs(row_map - center) <= radius, axis=1)
                        spatial_rows.append({
                            "case_id": case, "initial_state_id": meta["initial_state_id"],
                            "reset_state_sha256": meta["reset_state_sha256"],
                            "backbone": backbone, "condition": condition,
                            "grid_mapping_status": grid_info["spatial_mapping_status"],
                            "post_merge_grid_height": gh, "post_merge_grid_width": gw,
                            "response_centroid_model_xy": centroid.tolist(),
                            "cube_center_model_xy": moved_center.tolist(),
                            "cube_swept_region_relative_response_fraction": float(weights[local].sum() / weights.sum()),
                            "response_weight_sum": float(weights.sum()),
                        })
            if row_map is not None and all(k in delta_norm for k in ("toward", "away")):
                if all(float(delta_norm[k].sum()) > 0 for k in ("toward", "away")):
                    centroids = {}
                    for condition in ("toward", "away"):
                        w = delta_norm[condition]
                        centroids[condition] = (row_map * w[:, None]).sum(axis=0) / w.sum()
                    response_vector = centroids["toward"] - centroids["away"]
                    cosine = float(np.dot(response_vector, expected) /
                                   max(np.linalg.norm(response_vector) * np.linalg.norm(expected), 1e-12))
                    spatial_rows.append({
                        "case_id": case, "initial_state_id": meta["initial_state_id"],
                        "reset_state_sha256": meta["reset_state_sha256"],
                        "backbone": backbone, "condition": "toward_minus_away_direction_score",
                        "grid_mapping_status": grid_info["spatial_mapping_status"],
                        "response_centroid_model_xy": centroids["toward"].tolist(),
                        "away_response_centroid_model_xy": centroids["away"].tolist(),
                        "expected_camera_vector_away_to_toward_model_xy": expected.tolist(),
                        "response_centroid_difference_dot_expected": float(np.dot(response_vector, expected)),
                        "response_centroid_direction_cosine": cosine,
                        "directional_order_positive": bool(np.dot(response_vector, expected) > 0),
                    })
    return effects, spatial_rows


def sample_with_cross_attention_capture(decoder, cond, adapted, noise, num_steps: int,
                                        torch, explicit_sample) -> tuple[np.ndarray, np.ndarray]:
    """Capture only the measured saved-noise pass, after sampler parity is checked."""
    cross_by_block = [[] for _ in decoder.blocks]
    hooks = []
    for block_i, block in enumerate(decoder.blocks):
        def capture(_module, _inputs, output, idx=block_i):
            value = output[0] if isinstance(output, tuple) else output
            cross_by_block[idx].append(value.detach().float().mean(dim=1).cpu().numpy())
        hooks.append(block.cross_attn.register_forward_hook(capture))
    try:
        with torch.inference_mode():
            normalized_out = explicit_sample(decoder, cond, adapted, noise, num_steps)
    finally:
        for hook in hooks:
            hook.remove()
    counts = [len(items) for items in cross_by_block]
    if any(count != num_steps for count in counts):
        raise RuntimeError(f"Cross-attention capture count mismatch: observed={counts}, expected={num_steps}")
    cross_arr = np.stack([np.stack(items, axis=0) for items in cross_by_block], axis=2)
    # initial [flow_step, batch, block, hidden_dim] -> batch first
    cross_arr = np.transpose(cross_arr, (1, 0, 2, 3))
    return normalized_out.detach().float().cpu().numpy(), cross_arr


def run_head_batches(lock, observations, source_arrays, model_images, noises,
                     features, device, torch, head_specs=None, selected_cases=None) -> tuple[dict, list[dict], list[dict]]:
    from configs.registry import get_config
    from experiment_protocol import checkpoint_config
    from gym_aloha.constants import unnormalize_puppet_gripper_position
    from models.vla_train import VLATrainModel
    from scripts.analysis.probe_aloha_precontact_action import (
        assert_explicit_sampler_parity, map_aloha_action_to_qpos,
    )
    from scripts.analysis.probe_aloha_matched_action import explicit_sample, hash_array
    import scripts.analysis.probe_aloha_matched_action as existing_probe
    existing_probe.torch = torch

    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import mujoco
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    physics = env.unwrapped._env.physics
    model = physics.model.copy().ptr
    data = mujoco.MjData(model)
    if model.nu != 16:
        raise RuntimeError(f"Expected 16 absolute ALOHA actuators, got {model.nu}")
    ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=np.float64).copy()
    cube_geom = int(model.geom("red_box").id)
    right_fingers = [g for g in range(model.ngeom)
                     if "vx300s_right" in (model.geom(g).name or "") and "finger" in (model.geom(g).name or "")]
    if not right_fingers:
        raise RuntimeError("Donor finger geometries missing for action-target FK")
    cube_body = int(model.body("box").id)
    cube_joint = int(model.body_jntadr[cube_body])
    cube_adr = int(model.jnt_qposadr[cube_joint])

    case_ids = sorted(observations) if selected_cases is None else list(selected_cases)
    if not case_ids or not set(case_ids).issubset(observations):
        raise RuntimeError("Selected head-smoke reset IDs are empty or absent from the capture manifest")
    all_specs = [(backbone, seed, epoch) for backbone in BACKBONES
                 for seed in SEEDS for epoch in EPOCHS]
    head_specs = all_specs if head_specs is None else list(head_specs)
    if not head_specs or len(head_specs) != len(set(head_specs)) or not set(head_specs).issubset(all_specs):
        raise RuntimeError("Head checkpoint selection is empty, duplicated, or outside the locked matrix")
    rows = [(case, cond) for case in case_ids for cond in CONDITIONS]
    head_arrays, provenance_rows, effect_rows, geometry_rows = {}, [], [], []
    output_by_key = {}
    sampler_checked = False
    try:
        for backbone, seed, epoch in head_specs:
                    exp = BACKBONES[backbone]
                    ck = lock["inference_design"]["checkpoint_hashes"][f"{backbone}_seed_{seed}_epoch_{epoch}"]
                    checkpoint = torch.load(ROOT / ck["path"], map_location="cpu", weights_only=False)
                    cfg = checkpoint_config(get_config("aloha", exp), checkpoint, "aloha",
                                            verify_live_encoder=False)
                    from scripts.analysis.probe_aloha_matched_action import head_inference_signature
                    expected_signature = ck["head_inference_signature"]
                    if head_inference_signature(cfg) != expected_signature:
                        raise RuntimeError(f"Live head config differs from locked signature: {backbone}/s{seed}/e{epoch}")
                    if (cfg.task_text != TASK_TEXT or cfg.use_relative_actions is not False
                            or int(cfg.action_horizon) != 16 or int(cfg.inference_horizon) != 8
                            or int(cfg.action_dim) != 14):
                        raise RuntimeError(f"Active action/instruction configuration mismatch: {backbone}/s{seed}/e{epoch}")
                    head = VLATrainModel(cfg).to(device).eval()
                    head.load_state_dict(checkpoint["state_dict"], strict=True)
                    del checkpoint

                    embeds = np.stack([features[(case, cond, backbone)]["tokens"] for case, cond in rows])
                    image_masks = np.stack([features[(case, cond, backbone)]["image_mask"] for case, cond in rows])
                    states = np.stack([source_arrays[f"{case}_state"] for case, _ in rows]).astype(np.float32)
                    means = np.asarray(cfg.state_mean, dtype=np.float32)
                    stds = np.asarray(cfg.state_std, dtype=np.float32)
                    normalized_states = ((states - means) / (stds + 1e-8)).astype(np.float32)
                    embed_t = torch.from_numpy(embeds).to(device)
                    img_mask_t = torch.from_numpy(image_masks).to(device=device, dtype=torch.bool)
                    state_t = torch.from_numpy(normalized_states).to(device)
                    with torch.inference_mode():
                        cond_t, adapted_t = head._build_cond(embed_t, state_t, img_mask_t)
                    noise_np = np.stack([noises[case] for case, _ in rows]).astype(np.float32)
                    noise_t = torch.from_numpy(noise_np).to(device=device, dtype=cond_t.dtype)

                    if not sampler_checked:
                        assert_explicit_sampler_parity(head.decoder, cond_t, adapted_t,
                                                       noise_t, cfg.num_flow_steps,
                                                       torch, explicit_sample)
                        sampler_checked = True
                    normalized, cross_arr = sample_with_cross_attention_capture(
                        head.decoder, cond_t, adapted_t, noise_t, cfg.num_flow_steps,
                        torch, explicit_sample)
                    if normalized.shape != (len(rows), 16, 14):
                        raise RuntimeError(f"Unexpected decoder output shape: {normalized.shape}")
                    action_mean = np.asarray(cfg.action_mean, dtype=np.float32)
                    action_std = np.asarray(cfg.action_std, dtype=np.float32)
                    targets = normalized * action_std + action_mean
                    adapted_np = adapted_t.detach().float().cpu().numpy()
                    cond_np = cond_t.detach().float().cpu().numpy()
                    context_np = cond_np[:, :int(cfg.vlm_adapter_dim)]
                    noise_hashes = [tensor_hash(noise_t[i:i+1], torch) for i in range(len(rows))]
                    noise_src_hashes = [array_hash(noise_np[i]) for i in range(len(rows))]
                    norm_hash = hash_array(np.asarray([cfg.state_mean, cfg.state_std], dtype=np.float64))
                    action_hash = hash_array(np.asarray([cfg.action_mean, cfg.action_std], dtype=np.float64))
                    for i, (case, condition) in enumerate(rows):
                        key = (case, condition, backbone, seed, epoch)
                        item_name = "__".join(map(str, key))
                        output_by_key[key] = {
                            "target": targets[i], "normalized": normalized[i],
                            "adapted": adapted_np[i], "context": context_np[i],
                            "condition": cond_np[i], "cross_attention_mean": cross_arr[i],
                            "noise_sha256": noise_hashes[i],
                        }
                        for suffix, value in (
                                ("target", targets[i]), ("normalized", normalized[i]),
                                ("adapted", adapted_np[i]), ("context", context_np[i]),
                                ("condition", cond_np[i]),
                                ("cross_attention_mean", cross_arr[i]),
                                ("normalized_state", normalized_states[i])):
                            head_arrays[f"{suffix}__{item_name}"] = value
                        provenance_rows.append({
                            "case_id": case, "initial_state_id": observations[case]["initial_state_id"],
                            "reset_state_sha256": observations[case]["reset_state_sha256"],
                            "condition": condition, "backbone": backbone,
                            "training_seed": seed, "checkpoint_epoch": epoch,
                            "checkpoint_sha256": ck["sha256"],
                            "raw_layer16_sha256": array_hash(features[(case, condition, backbone)]["tokens"]),
                            "adapter_tokens_sha256": array_hash(adapted_np[i]),
                            "adapter_context_sha256": array_hash(context_np[i]),
                            "global_condition_sha256": array_hash(cond_np[i]),
                            "cross_attention_mean_sha256": array_hash(cross_arr[i]),
                            "normalized_target_sha256": array_hash(normalized[i]),
                            "absolute_target_sha256": array_hash(targets[i]),
                            "source_noise_sha256": noise_src_hashes[i],
                            "actual_torch_noise_sha256": noise_hashes[i],
                            "state_normalization_sha256": norm_hash,
                            "action_denormalization_sha256": action_hash,
                            "same_noise_tensor_across_conditions": True,
                            "predicted_actions_executed": False,
                        })
                    del embed_t, img_mask_t, state_t, cond_t, adapted_t, noise_t, normalized
                    del head
                    torch.cuda.empty_cache()

        # Bitwise no-op gate across every native VLM and all 18 trained heads.
        repeat_checks = []
        for case in case_ids:
            for backbone in sorted({spec[0] for spec in head_specs}):
                native = features[(case, "native", backbone)]
                repeat = features[(case, "repeat", backbone)]
                same_tokens = np.array_equal(native["tokens"], repeat["tokens"])
                same_mask = np.array_equal(native["image_mask"], repeat["image_mask"])
                if not same_tokens or not same_mask:
                    raise RuntimeError(f"VLM exact-repeat parity failed: {case}/{backbone}")
                repeat_checks.append({"case_id": case, "backbone": backbone,
                                      "layer16_and_masks_bitwise_equal": True})
                for _, seed, epoch in [spec for spec in head_specs if spec[0] == backbone]:
                        a = output_by_key[(case, "native", backbone, seed, epoch)]
                        b = output_by_key[(case, "repeat", backbone, seed, epoch)]
                        for field in ("adapted", "context", "condition", "cross_attention_mean", "normalized", "target"):
                            if not np.array_equal(a[field], b[field]):
                                raise RuntimeError(f"Head exact-repeat parity failed: {case}/{backbone}/s{seed}/e{epoch}/{field}")

        # Offline kinematic mapping of the first 8 de-normalized absolute target
        # states. No branch/step() call is made.
        for case in case_ids:
            base_qpos = source_arrays[f"{case}_qpos"].astype(np.float64)
            render = observations[case]["controlled_render"]
            direction = np.asarray(render["cube_to_donor_unit_xy"], dtype=np.float64)
            cube_base = base_qpos[cube_adr:cube_adr + 7].copy()
            baseline_target_positions = {}
            for backbone, seed, epoch in head_specs:
                        native_target = output_by_key[(case, "native", backbone, seed, epoch)]["target"]
                        positions = []
                        for target in native_target[:8]:
                            qpos = map_aloha_action_to_qpos(
                                base_qpos, target, unnormalize_puppet_gripper_position)
                            data.qpos[:] = qpos
                            mujoco.mj_forward(model, data)
                            positions.append(data.geom_xpos[right_fingers].mean(axis=0).copy())
                        baseline_target_positions[(backbone, seed, epoch)] = np.mean(positions, axis=0)

            for backbone, seed, epoch in head_specs:
                        base_xyz = baseline_target_positions[(backbone, seed, epoch)]
                        for condition in CONDITIONS:
                            output = output_by_key[(case, condition, backbone, seed, epoch)]
                            target_positions, clearances, saturated_dims = [], [], set()
                            sign_condition = condition.removeprefix("nuisance_")
                            signed = 1.0 if sign_condition == "toward" else -1.0 if sign_condition == "away" else 0.0
                            virtual_cube = cube_base.copy()
                            if condition in ("toward", "away"):
                                delta = direction * (0.015 * signed)
                                virtual_cube[:2] += delta
                            for action_step, target in enumerate(output["target"][:8], 1):
                                unclipped = map_aloha_action_to_qpos(
                                    base_qpos, target, unnormalize_puppet_gripper_position)
                                qpos = map_aloha_action_to_qpos(
                                    base_qpos, target, unnormalize_puppet_gripper_position, ctrlrange)
                                saturated_dims.update(np.flatnonzero(~np.isclose(
                                    unclipped[:16], qpos[:16], atol=1e-7, rtol=0)).tolist())
                                qpos[cube_adr:cube_adr + 7] = virtual_cube
                                data.qpos[:] = qpos
                                mujoco.mj_forward(model, data)
                                finger = data.geom_xpos[right_fingers].mean(axis=0).copy()
                                distances = []
                                for finger_geom in right_fingers:
                                    endpoints = np.zeros(6, dtype=np.float64)
                                    distances.append(float(mujoco.mj_geomDistance(
                                        model, data, cube_geom, finger_geom, 2.0, endpoints)))
                                dist = min(distances)
                                target_positions.append(finger)
                                clearances.append(float(dist))
                                geometry_rows.append({
                                    "case_id": case, "condition": condition,
                                    "backbone": backbone, "training_seed": seed,
                                    "checkpoint_epoch": epoch, "dispatch_step_1based": action_step,
                                    "cube_virtual_xyz_m": data.geom_xpos[cube_geom].copy().tolist(),
                                    "right_finger_centroid_xyz_m": finger.tolist(),
                                    "cube_right_finger_surface_clearance_m": float(dist),
                                    "actuator_saturated_dimensions": json.dumps(sorted(saturated_dims)),
                                })
                            target_mean = np.mean(target_positions, axis=0)
                            correction = target_mean - base_xyz
                            projection = (float(np.dot(correction[:2], direction * signed))
                                          if signed else 0.0)
                            base_projection = (float(np.dot(correction[:2], direction * signed))
                                               if condition.startswith("nuisance_") else np.nan)
                            effect_rows.append({
                                "case_id": case, "initial_state_id": observations[case]["initial_state_id"],
                                "reset_state_sha256": observations[case]["reset_state_sha256"],
                                "condition": condition, "backbone": backbone,
                                "training_seed": seed, "checkpoint_epoch": epoch,
                                "target_chunk_relative_l2_vs_native": metric(
                                    output_by_key[(case, "native", backbone, seed, epoch)]["target"],
                                    output["target"])["relative_l2"],
                                "first8_target_mean_abs_delta": float(np.mean(np.abs(
                                    output["target"][:8] - output_by_key[
                                        (case, "native", backbone, seed, epoch)]["target"][:8]))),
                                "first8_mean_target_fingertip_xyz_m": target_mean.tolist(),
                                "first8_mean_target_fingertip_delta_from_native_xyz_m": correction.tolist(),
                                "projection_on_signed_cube_shift_m": projection,
                                "min_first8_cube_finger_clearance_m": float(np.min(clearances)),
                                "mean_first8_cube_finger_clearance_m": float(np.mean(clearances)),
                                "actuator_saturated_dimensions_first8": json.dumps(sorted(saturated_dims)),
                                "kinematic_proxy_only": True,
                            })
    finally:
        env.close()
    np.savez_compressed(RESULTS / "head_path_outputs.npz", **head_arrays)
    return output_by_key, provenance_rows, effect_rows, geometry_rows, repeat_checks


def summarize(features, observations, raw_rows, spatial_rows, head_effect_rows,
              provenance_rows, repeat_checks, grids, lock) -> dict:
    raw_by_key = {(r["case_id"], r["backbone"], r["condition"]): r for r in raw_rows}
    direction_rows = [r for r in spatial_rows if r.get("condition") == "toward_minus_away_direction_score"]
    action_summary = []
    for case, meta in observations.items():
        for backbone in BACKBONES:
            signed_results = {}
            for direction in ("toward", "away"):
                shift_condition = direction
                nuisance_condition = f"nuisance_{direction}"
                shift = [r for r in head_effect_rows if r["case_id"] == case
                         and r["backbone"] == backbone and r["checkpoint_epoch"] == 250
                         and r["condition"] == shift_condition]
                nuisance = [r for r in head_effect_rows if r["case_id"] == case
                            and r["backbone"] == backbone and r["checkpoint_epoch"] == 250
                            and r["condition"] == nuisance_condition]
                shift_med = float(np.median([r["projection_on_signed_cube_shift_m"] for r in shift]))
                nuisance_med = float(np.median([r["projection_on_signed_cube_shift_m"] for r in nuisance]))
                signed_results[direction] = {
                    "median_across_training_seeds_shift_projection_m": shift_med,
                    "median_across_training_seeds_nuisance_projection_m": nuisance_med,
                    "passes_direction_and_nuisance_screen": shift_med > max(0.0, nuisance_med),
                }
            action_summary.append({
                "case_id": case, "initial_state_id": meta["initial_state_id"],
                "reset_state_sha256": meta["reset_state_sha256"], "backbone": backbone,
                "both_signed_shift_screens_pass": all(v["passes_direction_and_nuisance_screen"]
                                                        for v in signed_results.values()),
                "directions": signed_results,
            })

    feature_summary = []
    for backbone in BACKBONES:
        per_reset = []
        for case in observations:
            passes = True
            effects = {}
            for direction in ("toward", "away"):
                shift_r = raw_by_key[(case, backbone, direction)]["image_relative_l2_vs_native"]
                nuisance_r = raw_by_key[(case, backbone, f"nuisance_{direction}")]["image_relative_l2_vs_native"]
                effects[direction] = {"shift_relative_l2": shift_r, "nuisance_relative_l2": nuisance_r,
                                      "shift_exceeds_nuisance": shift_r > nuisance_r}
                passes &= shift_r > nuisance_r
            per_reset.append({"case_id": case,
                              "reset_state_sha256": observations[case]["reset_state_sha256"],
                              "both_directions_exceed_nuisance": bool(passes),
                              "directions": effects})
        feature_summary.append({
            "backbone": backbone, "reset_count": len(per_reset),
            "resets_with_both_shift_responses_above_nuisance": sum(
                row["both_directions_exceed_nuisance"] for row in per_reset),
            "passes_descriptive_5_of_6_rule": sum(row["both_directions_exceed_nuisance"]
                                                    for row in per_reset) >= 5,
            "per_reset": per_reset,
        })
    spatial_summary = []
    for backbone in BACKBONES:
        values = [r for r in direction_rows if r["backbone"] == backbone]
        spatial_summary.append({
            "backbone": backbone, "spatial_mapping_available_resets": len(values),
            "resets_with_positive_ordered_centroid": sum(r["directional_order_positive"] for r in values),
            "passes_descriptive_5_of_6_rule": len(values) == 6 and sum(
                r["directional_order_positive"] for r in values) >= 5,
            "per_reset": values,
        })
    return {
        "status": "complete_exploratory_probe",
        "reset_count": len(observations),
        "reset_hashes": {case: meta["reset_state_sha256"] for case, meta in observations.items()},
        "raw_layer16_summary": feature_summary,
        "spatial_response_summary": spatial_summary,
        "action_direction_summary_epoch250": action_summary,
        "repeat_parity_rows": len(repeat_checks),
        "repeat_parity_passed": True,
        "head_prediction_rows": len(provenance_rows),
        "training_performed": False,
        "predicted_actions_executed": False,
        "population_confirmation": False,
        "selection_and_thresholds": lock["effect_criteria"],
    }


def run_inference() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    import huggingface_hub
    if not torch.cuda.is_available():
        raise RuntimeError("Locked inference requires an available CUDA device")
    if torch.__version__ != "2.10.0":
        raise RuntimeError(f"Expected Torch 2.10.0, found {torch.__version__}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    lock, observations, source_arrays, model_images, noises, runner_lock = locked_inputs()
    features, raw_rows, grids, _ = load_raw_vlm_reuse(observations, runner_lock)
    overlay = lock["runtime_overlay"]["overlay"]
    if Path(os.environ.get("ACTION_OMNI_HF_OVERLAY_ROOT", "")).resolve().as_posix() != overlay["source_root"]:
        raise RuntimeError("Use the locked layer-16 overlay launcher")
    if transformers.__version__ != overlay["transformers_version"] or huggingface_hub.__version__ != overlay["huggingface_hub_version"]:
        raise RuntimeError("Loaded Transformers/Hub differs from locked compatibility overlay")
    if RESULTS.exists() and any(RESULTS.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty inference output: {RESULTS}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / "run_status.json", {
        "status": "running", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_lock_sha256": sha256_file(OUT / "protocol_lock.json"),
        "runner_lock_sha256": sha256_file(RUNNER_LOCK_PATH),
        "raw_vlm_inference_reused_from": str(RAW_VLM_SOURCE.relative_to(ROOT).as_posix()),
        "model_inference_run": True, "training_performed": False,
        "predicted_actions_executed": False,
    })
    try:
        device = torch.device("cuda")
        raw_effects, spatial_rows = feature_effects(features, observations, grids)
        shutil.copyfile(RAW_VLM_SOURCE / "raw_layer16_features.npz",
                        RESULTS / "raw_layer16_features.npz")
        write_csv(RESULTS / "raw_layer16_rows.csv", raw_rows)
        write_csv(RESULTS / "raw_feature_effects.csv", raw_effects)
        write_csv(RESULTS / "spatial_response_rows.csv", spatial_rows)
        output, head_rows, head_effects, geometry_rows, repeats = run_head_batches(
            lock, observations, source_arrays, model_images, noises, features, device, torch)
        write_csv(RESULTS / "head_path_manifest.csv", head_rows)
        write_csv(RESULTS / "head_path_effects.csv", head_effects)
        write_csv(RESULTS / "action_target_geometry.csv", geometry_rows)
        summary = summarize(features, observations, raw_effects, spatial_rows,
                            head_effects, head_rows, repeats, grids, lock)
        write_json(RESULTS / "summary.json", summary)
        write_json(RESULTS / "repeat_parity.json", {
            "status": "pass", "checks": repeats, "all_layer16_adapter_context_decoder_action_repeats_equal": True,
        })
        write_report(summary)
        manifest = finalize_run_manifest(RESULTS, "complete", {
            "protocol_lock_sha256": sha256_file(OUT / "protocol_lock.json"),
            "run_started_utc": json.loads((RESULTS / "run_status.json").read_text())["started_utc"],
            "run_completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "torch_version": torch.__version__, "cuda_device": torch.cuda.get_device_name(0),
            "reset_count": 6, "condition_count": 6, "head_prediction_rows": len(head_rows),
            "raw_vlm_rows": len(raw_rows), "repeat_parity_passed": True,
            "raw_vlm_inference_reused": True,
            "raw_vlm_source": RAW_VLM_SOURCE.relative_to(ROOT).as_posix(),
            "raw_vlm_source_archive_sha256": sha256_file(RAW_VLM_SOURCE / "raw_layer16_features.npz"),
            "raw_vlm_source_receipt_sha256": sha256_file(OUT / "raw_vlm_reuse_receipt.json"),
            "head_inference_performed_in_this_run": True,
            "training_performed": False, "predicted_actions_executed": False,
        })
    except Exception as exc:
        write_json(RESULTS / "run_status.json", {
            "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
            "protocol_lock_sha256": sha256_file(OUT / "protocol_lock.json"),
            "training_performed": False, "predicted_actions_executed": False,
        })
        raise


def write_report(summary: dict) -> None:
    lines = [
        "# ALOHA layer-16 cube-shift probe", "",
        "This is a six-reset archived check screen. Reset selection did not use reward, success, winner, or stage progress. The full archived cohort informed the broader study design, so this is not fresh population confirmation. No actions were stepped and no training occurred.", "",
        "## Frozen scope", "",
        "- Six distinct `reset_state_sha256` values; all conditions and model/seed/epoch combinations are repeated measures nested within each physical reset.",
        "- Native top-camera reset image, exact duplicate, cube-only +/-15 mm cloned-render shifts, and post-resize visible-table nuisance edits matched in changed-pixel count.",
        "- Raw adapter-input layer-16 features, native adapters/context, DiT cross-attention outputs and target actions were collected with common saved noise.",
        "- Action-target geometry is a MuJoCo FK proxy; predicted actions were not executed.", "",
        "## Results", "",
        "The tables report the reset-level response and nuisance comparison. The 5/6 rules are descriptive screens, not significance tests.", "",
        "### Adapter-input layer 16", "",
        "| Backbone | Resets with both signed image-shift responses above nuisance | Rule passed |",
        "| --- | ---: | --- |",
    ]
    for row in summary["raw_layer16_summary"]:
        lines.append(f"| {row['backbone']} | {row['resets_with_both_shift_responses_above_nuisance']}/6 | {row['passes_descriptive_5_of_6_rule']} |")
    lines.extend(["", "### Spatial response", "", "| Backbone | Grid-mapped resets | Positive ordered centroids | Rule passed |",
                  "| --- | ---: | ---: | --- |"])
    for row in summary["spatial_response_summary"]:
        lines.append(f"| {row['backbone']} | {row['spatial_mapping_available_resets']}/6 | {row['resets_with_positive_ordered_centroid']} | {row['passes_descriptive_5_of_6_rule']} |")
    lines.extend(["", "### Final-epoch action direction", "", "| Backbone | Reset groups with both directions above nuisance |",
                  "| --- | ---: |"])
    for backbone in BACKBONES:
        rows = [r for r in summary["action_direction_summary_epoch250"] if r["backbone"] == backbone]
        lines.append(f"| {backbone} | {sum(r['both_signed_shift_screens_pass'] for r in rows)}/6 |")
    lines.extend(["", "## Limits", "",
                  "A positive feature response shows sensitivity to these synthetic image perturbations; it does not establish that layer 16 alone causes pickup. A decoder response is conditional on each native learned adapter and head. Cross-backbone feature axes are not treated as aligned. Table-noise controls are intentionally out of distribution. Kinematic target geometry is not contact or success. This six-reset archive screen cannot establish a population effect.", "",
                  "See `raw_feature_effects.csv`, `spatial_response_rows.csv`, `head_path_effects.csv`, `action_target_geometry.csv`, and `run_manifest.json` for row-level values and hashes.", ""])
    (RESULTS / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--run-inference", action="store_true")
    parser.add_argument("--gpu-slot-approved", action="store_true")
    args = parser.parse_args()
    if args.run_inference and not args.gpu_slot_approved:
        raise RuntimeError("GPU inference remains gated until evaluator review and parent authorization")
    if args.check_only:
        lock, observations, _, _, _, _ = locked_inputs()
        print(f"Layer-16 probe inputs accepted: {len(observations)} resets; lock {sha256_file(OUT / 'protocol_lock.json')}")
        return
    run_inference()


if __name__ == "__main__":
    main()
