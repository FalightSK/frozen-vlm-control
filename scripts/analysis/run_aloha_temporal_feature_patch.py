"""Patch first-contact layer-16 image tokens into the preceding ALOHA query.

The input builder replays only saved benchmark actions. This runner performs
frozen-model inference on the saved pre-contact/contact images and never trains
or steps newly predicted actions in the simulator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analysis"))

INPUT_DIR = ROOT / "tmp/aloha_temporal_feature_patch"
INPUT_MANIFEST = INPUT_DIR / "manifest.json"
INPUT_ROWS = INPUT_DIR / "observation_inputs.csv"
INPUT_ARCHIVE = INPUT_DIR / "temporal_patch_inputs.npz"
OUTPUT_DIR = INPUT_DIR / "inference"
MODELS = ("GR00T", "Qwen")
BACKBONE_KEYS = {"GR00T": "groot", "Qwen": "qwen3vl"}
CONDITIONS = ("pre_native", "pre_noop", "pre_roi_contact", "pre_background_contact",
              "contact_native", "contact_roi_pre")
ACTION_GROUPS = {
    "left_arm": slice(0, 6), "left_gripper": slice(6, 7),
    "right_arm": slice(7, 13), "right_gripper": slice(13, 14),
}
PARITY_TOLERANCE = 1e-4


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


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parse_json_array(value: str, name: str) -> list[float]:
    try:
        result = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {name} JSON: {value!r}") from exc
    if not isinstance(result, list) or len(result) != 4:
        raise ValueError(f"Expected four pixel coordinates for {name}, got {result!r}")
    return [float(item) for item in result]


def load_inputs(smoke: bool) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    if not INPUT_MANIFEST.is_file() or not INPUT_ROWS.is_file() or not INPUT_ARCHIVE.is_file():
        raise FileNotFoundError("Run build_aloha_temporal_patch_inputs.py first")
    manifest = json.loads(INPUT_MANIFEST.read_text(encoding="utf-8"))
    allowed_statuses = {"smoke", "complete"} if smoke else {"complete"}
    if (manifest.get("schema") != "aloha_temporal_feature_patch_inputs_v1"
            or manifest.get("status") not in allowed_statuses):
        raise ValueError(f"Input bundle status must be one of {sorted(allowed_statuses)}")
    for name, path in (("observation_inputs.csv", INPUT_ROWS), ("temporal_patch_inputs.npz", INPUT_ARCHIVE)):
        expected = manifest.get("files", {}).get(name, {}).get("sha256")
        if not expected or sha256_file(path) != expected:
            raise ValueError(f"Input bundle hash mismatch: {name}")
    all_rows = list(csv.DictReader(INPUT_ROWS.open(newline="", encoding="utf-8-sig")))
    excluded_rows = [row for row in all_rows if row.get("status") != "eligible"]
    rows = [row for row in all_rows if row.get("status") == "eligible"]
    if len(rows) != int(manifest.get("eligible_model_trajectory_count", -1)):
        raise ValueError("Eligible input-row count differs from the input manifest")
    if not rows:
        raise ValueError("Input bundle has no source trajectories")
    if smoke:
        rows = rows[:1]
    elif int(manifest.get("selected_reset_count", 0)) < 10:
        raise ValueError("Full run requires at least 10 selected physical resets; input bundle is still a smoke sample")
    arrays = {}
    with np.load(INPUT_ARCHIVE, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
    for row in rows:
        if (row.get("replay_state_reward_parity") != "True"
                or row.get("live_contact_predicate_matches_saved_physics") != "True"):
            raise ValueError(f"Saved replay/contact validation failed: {row.get('case_id')}")
        pre, contact = int(row["pre_action_count"]), int(row["contact_action_1based"])
        if not pre < contact <= pre + 8:
            raise ValueError(f"Contact is not inside the selected pre-query chunk: {row['case_id']}")
        if int(row["cube_table_contact_count"]) < 1 or float(row["cube_bottom_clearance_m"]) >= 0.02:
            raise ValueError(f"Contact frame is not confirmed table-supported: {row['case_id']}")
        case_id = row["case_id"]
        for column in ("pre_image_key", "contact_image_key", "pre_state_key", "pre_saved_executed_actions8_key"):
            key = row[column]
            if key not in arrays:
                raise ValueError(f"Missing input array {key!r} for {case_id}")
        for column in ("pre_image_key", "contact_image_key"):
            if array_hash(arrays[row[column]]) != row[f"{column.removesuffix('_key')}_array_sha256"]:
                raise ValueError(f"Image hash mismatch for {case_id}/{column}")
        for array_key, expected_hash, label in (
            (row["pre_state_key"], row["pre_state_sha256"], "pre state"),
            (row["contact_state_key"], row["contact_state_sha256"], "contact state"),
            (row["pre_saved_executed_actions8_key"], row["pre_saved_executed_actions8_sha256"], "saved actions"),
        ):
            if array_key not in arrays or array_hash(arrays[array_key]) != expected_hash:
                raise ValueError(f"{label} hash mismatch for {case_id}")
    manifest["excluded_source_row_count"] = len(excluded_rows)
    manifest["all_source_row_count"] = len(all_rows)
    return manifest, rows, arrays


def get_masks(inputs: dict, image_mask_t, torch) -> tuple[np.ndarray, np.ndarray]:
    image_mask = image_mask_t[0].detach().cpu().numpy().astype(bool)
    attention = inputs.get("attention_mask")
    if attention is None:
        valid = np.ones_like(image_mask, dtype=bool)
    else:
        valid = attention[0].detach().cpu().numpy().astype(bool)
        if len(valid) < len(image_mask):
            valid = np.pad(valid, (0, len(image_mask) - len(valid)), constant_values=False)
        valid = valid[:len(image_mask)]
    if np.any(image_mask & ~valid):
        raise ValueError("VLM image tokens overlap processor padding")
    return image_mask, valid


def build_spatial_masks(model, inputs, image_mask: np.ndarray, roi_box_source: list[float],
                        background_box_source: list[float], source_size: tuple[int, int],
                        width: int, height: int) -> tuple[np.ndarray, np.ndarray, dict]:
    from scripts.analysis.run_aloha_layer16_cube_shift_probe import processor_grid

    grid = processor_grid(model, inputs, int(image_mask.sum()), width, height)
    if grid["spatial_mapping_status"] != "verified_postmerge_row_major":
        raise ValueError(f"Cannot map image region to layer-16 tokens: {grid['spatial_mapping_reason']}")
    grid_h, grid_w = int(grid["post_merge_grid_height"]), int(grid["post_merge_grid_width"])
    image_indices = np.flatnonzero(image_mask)
    if len(image_indices) != grid_h * grid_w:
        raise ValueError("Verified image grid does not match image-token positions")
    rows, cols = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    x_centers = (cols.reshape(-1) + 0.5) * width / grid_w
    y_centers = (rows.reshape(-1) + 0.5) * height / grid_h
    src_width, src_height = source_size

    def box_mask(box: list[float]) -> np.ndarray:
        x0, y0, x1, y1 = box
        x0, x1 = x0 * width / src_width, x1 * width / src_width
        y0, y1 = y0 * height / src_height, y1 * height / src_height
        return ((x_centers >= x0) & (x_centers < x1) & (y_centers >= y0) & (y_centers < y1))

    roi_cells = box_mask(roi_box_source)
    if not roi_cells.any() or roi_cells.sum() > len(image_indices) // 2:
        raise ValueError(f"ROI maps to an invalid number of visual tokens: {int(roi_cells.sum())}")
    background_cells = box_mask(background_box_source)
    if int(background_cells.sum()) != int(roi_cells.sum()):
        # Coarse 6x9 grids can map equal-area boxes to different token counts
        # because the boxes fall at different grid offsets. Keep the control
        # centered in its selected background box and match the ROI token count.
        x0, y0, x1, y1 = background_box_source
        x0, x1 = x0 * width / src_width, x1 * width / src_width
        y0, y1 = y0 * height / src_height, y1 * height / src_height
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        cell_width, cell_height = width / grid_w, height / grid_h
        halo = (x_centers >= x0 - cell_width) & (x_centers <= x1 + cell_width)
        halo &= (y_centers >= y0 - cell_height) & (y_centers <= y1 + cell_height)
        halo &= ~roi_cells
        candidates = np.flatnonzero(halo)
        if len(candidates) < int(roi_cells.sum()):
            raise ValueError("Not enough spatially distant background tokens for matched control")
        distance = np.square(x_centers[candidates] - center_x) + np.square(y_centers[candidates] - center_y)
        selected = candidates[np.argsort(distance, kind="stable")[:int(roi_cells.sum())]]
        background_cells = np.zeros_like(roi_cells)
        background_cells[selected] = True
    roi_mask = np.zeros_like(image_mask)
    background_mask = np.zeros_like(image_mask)
    roi_mask[image_indices[roi_cells]] = True
    background_mask[image_indices[background_cells]] = True
    if np.any(roi_mask & background_mask):
        raise ValueError("Background token control overlaps cube/gripper ROI")
    return roi_mask, background_mask, {
        **grid, "roi_token_count": int(roi_mask.sum()),
        "background_token_count": int(background_mask.sum()),
        "roi_token_indices": np.flatnonzero(roi_mask).tolist(),
        "background_token_indices": np.flatnonzero(background_mask).tolist(),
        "background_token_selection": "exact_bbox_centers" if int(box_mask(background_box_source).sum()) == int(roi_cells.sum())
        else "nearest_grid_centers_within_one_cell_halo_of_background_box",
    }


def action_metrics(reference: np.ndarray, changed: np.ndarray, prefix: str) -> dict:
    diff = np.asarray(changed, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    row = {}
    for group, section in ACTION_GROUPS.items():
        values = diff[:8, section]
        row[f"{prefix}_{group}_signed_mean"] = float(values.mean())
        row[f"{prefix}_{group}_mae"] = float(np.abs(values).mean())
        row[f"{prefix}_{group}_max_abs"] = float(np.abs(values).max())
    row[f"{prefix}_first8_mae"] = float(np.abs(diff[:8]).mean())
    row[f"{prefix}_full16_mae"] = float(np.abs(diff).mean())
    return row


def feature_delta(reference: np.ndarray, changed: np.ndarray, prefix: str) -> dict:
    left = np.asarray(reference, dtype=np.float64).reshape(-1)
    right = np.asarray(changed, dtype=np.float64).reshape(-1)
    delta = right - left
    return {f"{prefix}_rms": float(np.sqrt(np.mean(right * right))),
            f"{prefix}_mean_abs_delta": float(np.mean(np.abs(delta))),
            f"{prefix}_relative_l2_delta": float(np.linalg.norm(delta) / max(np.linalg.norm(left), 1e-12))}


def query_condition(head, cfg, tokens, image_mask, valid_mask, state, x0, native,
                    noise_meta: dict, torch, device: str) -> tuple[np.ndarray, dict, dict]:
    from scripts.analysis.run_aloha_balanced_pickup_probe import inspect_action_head_query

    _, _, result = inspect_action_head_query(
        head, cfg, tokens, image_mask, valid_mask, state,
        int(noise_meta["seed"]), int(noise_meta["draws_skipped_before_x0"]), device,
        explicit_x0=x0, sample_with_x0=native.flow.native_sample_with_x0)
    arrays = result["details"]["features"]
    commands = native.flow.native_commands("aloha", np.asarray(result["raw_chunk"], dtype=np.float32)[None], cfg)[0]
    return np.asarray(commands, dtype=np.float32), arrays, result


def build_query_inputs(vlm, cfg, image_array: np.ndarray, instruction: str,
                       torch, device: str) -> tuple[dict, object, np.ndarray, np.ndarray, dict]:
    from data.aloha.dataset import resize_frame
    from scripts.analysis.run_aloha_layer16_cube_shift_probe import processor_grid

    image = resize_frame(image_array, int(cfg.aloha_img_w), int(cfg.aloha_img_h))
    inputs = vlm.build_vlm_inputs([image], [instruction], device)
    with torch.inference_mode():
        tokens, image_mask_t = vlm.encode_vlm(inputs)
    if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[-1] != 2048:
        raise ValueError(f"Unexpected layer-16 shape {tuple(tokens.shape)}")
    image_mask, valid_mask = get_masks(inputs, image_mask_t, torch)
    if int(image_mask.sum()) <= 0:
        raise ValueError("Unexpected empty image-token set")
    grid = processor_grid(vlm, inputs, int(image_mask.sum()), int(cfg.aloha_img_w), int(cfg.aloha_img_h))
    if grid["spatial_mapping_status"] != "verified_postmerge_row_major":
        raise ValueError(f"Unverified VLM token layout: {grid['spatial_mapping_reason']}")
    if inputs.get("attention_mask") is not None:
        ids = inputs["input_ids"][0].detach().cpu().numpy()
        attention = inputs["attention_mask"][0].detach().cpu().numpy()
    else:
        ids = np.zeros(tokens.shape[1], dtype=np.int64)
        attention = valid_mask.astype(np.uint8)
    return inputs, tokens[0], image_mask, valid_mask, {
        "grid": grid, "input_ids_sha256": array_hash(ids),
        "attention_mask_sha256": array_hash(attention),
        "raw_layer16_sha256": tensor_hash(tokens[0], torch),
        "processor_tensor_hashes": {key: tensor_hash(value, torch)
                                    for key, value in inputs.items() if torch.is_tensor(value)},
    }


def tensor_hash(value, torch) -> str:
    tensor = value.detach().contiguous().cpu()
    raw = tensor.view(torch.uint8).numpy().tobytes()
    header = json.dumps((tuple(tensor.shape), str(tensor.dtype)), separators=(",", ":")).encode()
    return hashlib.sha256(header + raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run one source trajectory through both heads")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    manifest, rows, arrays = load_inputs(args.smoke)
    if args.device != "cuda":
        raise ValueError("This probe is locked to CUDA inference")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from scripts.analysis.run_aloha_rescue_feature_trace import prepare_native_runtime
    torch, native, runtime = prepare_native_runtime({})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    action_rows, raw_arrays, patch_meta = [], {}, {}
    source_parity, x0_hashes = [], {}
    start = time.time()

    for seed in sorted({int(row["training_seed"]) for row in rows}):
        seed_rows = [row for row in rows if int(row["training_seed"]) == seed]
        for model_name in MODELS:
            vlm, head, cfg, result = native.flow.probe.load_modules(
                "aloha", BACKBONE_KEYS[model_name], seed, device)
            if int(cfg.vlm_extract_layers[-1]) != 16 or int(cfg.action_horizon) != 16 or int(cfg.inference_horizon) != 8:
                raise ValueError(f"Unexpected active inference config for {model_name}/seed{seed}")
            checkpoint_path = native.flow.probe.final_paths("aloha", BACKBONE_KEYS[model_name], seed)[1]
            checkpoint_hash = sha256_file(checkpoint_path)
            if result.get("checkpoint_sha256") != checkpoint_hash:
                raise ValueError(f"Active checkpoint hash mismatch for {model_name}/seed{seed}")

            for row in seed_rows:
                case_id = row["case_id"]
                instruction = row["task_text"]
                if instruction != str(cfg.task_text):
                    raise ValueError(f"Locked task instruction differs for {case_id}/{model_name}")
                pre_image = arrays[row["pre_image_key"]]
                contact_image = arrays[row["contact_image_key"]]
                pre_state = arrays[row["pre_state_key"]].astype(np.float32)
                source_actions8 = arrays[row["pre_saved_executed_actions8_key"]].astype(np.float32)
                source_width, source_height = int(pre_image.shape[1]), int(pre_image.shape[0])
                if contact_image.shape != pre_image.shape:
                    raise ValueError(f"Temporal images differ in shape for {case_id}")

                pre_inputs, pre_tokens, pre_image_mask, pre_valid_mask, pre_info = build_query_inputs(
                    vlm, cfg, pre_image, instruction, torch, device)
                contact_inputs, contact_tokens, contact_image_mask, contact_valid_mask, contact_info = build_query_inputs(
                    vlm, cfg, contact_image, instruction, torch, device)
                for name, left, right in (("sequence", pre_tokens.shape, contact_tokens.shape),
                                          ("image mask", pre_image_mask, contact_image_mask),
                                          ("valid mask", pre_valid_mask, contact_valid_mask),
                                          ("input IDs", pre_inputs["input_ids"], contact_inputs["input_ids"])):
                    if isinstance(left, tuple):
                        equal = left == right
                    elif hasattr(left, "detach"):
                        equal = bool(torch.equal(left, right))
                    else:
                        equal = np.array_equal(left, right)
                    if not equal:
                        raise ValueError(f"Pre/contact {name} layout differs for {case_id}/{model_name}")
                if pre_info["grid"]["image_grid_thw"] != contact_info["grid"]["image_grid_thw"]:
                    raise ValueError(f"Pre/contact image grid differs for {case_id}/{model_name}")

                roi_box = parse_json_array(row["roi_bbox_union_xyxy_pixels"], "ROI box")
                bg_box = parse_json_array(row["background_bbox_xyxy_pixels"], "background box")
                roi_mask, bg_mask, roi_info = build_spatial_masks(
                    vlm, pre_inputs, pre_image_mask, roi_box, bg_box,
                    (source_width, source_height), int(cfg.aloha_img_w), int(cfg.aloha_img_h))
                roi_indices = np.flatnonzero(roi_mask)
                bg_indices = np.flatnonzero(bg_mask)
                if not np.array_equal(roi_indices, np.flatnonzero(build_spatial_masks(
                        vlm, contact_inputs, contact_image_mask, roi_box, bg_box,
                        (source_width, source_height), int(cfg.aloha_img_w), int(cfg.aloha_img_h))[0])):
                    raise ValueError(f"ROI token mapping changed across time for {case_id}/{model_name}")

                pre_tokens_np = pre_tokens.detach().float().cpu().numpy()
                contact_tokens_np = contact_tokens.detach().float().cpu().numpy()
                raw_arrays[f"{case_id}__{model_name}__layer16_pre_roi"] = pre_tokens_np[roi_indices]
                raw_arrays[f"{case_id}__{model_name}__layer16_contact_roi"] = contact_tokens_np[roi_indices]
                raw_arrays[f"{case_id}__{model_name}__layer16_pre_background"] = pre_tokens_np[bg_indices]
                raw_arrays[f"{case_id}__{model_name}__layer16_contact_background"] = contact_tokens_np[bg_indices]
                roi_feature_change = feature_delta(pre_tokens_np[roi_indices], contact_tokens_np[roi_indices],
                                                   "roi_layer16_contact_vs_pre")
                background_feature_change = feature_delta(pre_tokens_np[bg_indices], contact_tokens_np[bg_indices],
                                                          "background_layer16_contact_vs_pre")

                source_case = {
                    "policy_sampling_seed": int(row["policy_sampling_seed"]),
                    "source_replan_index": int(row["source_replan_index"]),
                }
                x0, noise_meta = native.explicit_x0(
                    source_case, {"draw_id": "source"}, cfg, device)
                x0_hashes[(case_id, model_name)] = noise_meta["x0_sha256"]
                pre_queries = {
                    "pre_native": pre_tokens,
                    "pre_noop": pre_tokens.clone(),
                    "pre_roi_contact": pre_tokens.clone(),
                    "pre_background_contact": pre_tokens.clone(),
                    "contact_native": contact_tokens,
                    "contact_roi_pre": contact_tokens.clone(),
                }
                pre_queries["pre_noop"][torch.as_tensor(roi_indices, device=device)] = pre_tokens[
                    torch.as_tensor(roi_indices, device=device)]
                roi_t = torch.as_tensor(roi_indices, device=device)
                bg_t = torch.as_tensor(bg_indices, device=device)
                pre_queries["pre_roi_contact"][roi_t] = contact_tokens[roi_t]
                pre_queries["pre_background_contact"][bg_t] = contact_tokens[bg_t]
                pre_queries["contact_roi_pre"][roi_t] = pre_tokens[roi_t]

                conditions_out = {}
                for condition in CONDITIONS:
                    condition_tokens = pre_queries[condition]
                    condition_image_mask = contact_image_mask if condition.startswith("contact_") else pre_image_mask
                    condition_valid_mask = contact_valid_mask if condition.startswith("contact_") else pre_valid_mask
                    query_started = time.perf_counter()
                    actions, features, _ = query_condition(
                        head, cfg, condition_tokens, torch.as_tensor(condition_image_mask, device=device),
                        torch.as_tensor(condition_valid_mask, device=device), pre_state, x0,
                        native, noise_meta, torch, device)
                    query_elapsed = time.perf_counter() - query_started
                    conditions_out[condition] = {"actions": actions, "features": features}
                    raw_arrays[f"{case_id}__{model_name}__{condition}__actions"] = actions
                    if "context" in features:
                        raw_arrays[f"{case_id}__{model_name}__{condition}__adapter_context"] = np.asarray(
                            features["context"], dtype=np.float32)

                base_actions = conditions_out["pre_native"]["actions"]
                noop_actions = conditions_out["pre_noop"]["actions"]
                noop_error = float(np.max(np.abs(base_actions - noop_actions)))
                if noop_error > 1e-7:
                    raise ValueError(f"Identity feature patch changed action output: {case_id}/{model_name}")
                is_source_model = model_name == row["source_policy"]
                source_error = float(np.max(np.abs(base_actions[:8] - source_actions8))) if is_source_model else ""
                source_pass = bool(source_error <= PARITY_TOLERANCE) if is_source_model else "not_source_policy"
                if is_source_model and not source_pass:
                    raise ValueError(f"Native pre-dispatch first-eight parity failed for {case_id}/{model_name}: {source_error:.8g}")
                source_parity.append({
                    "case_id": case_id, "seed": seed, "source_policy": row["source_policy"],
                    "query_backbone": model_name, "source_model_query": is_source_model,
                    "max_abs_first8_error_vs_saved_actions": source_error,
                    "passed": source_pass, "tolerance": PARITY_TOLERANCE,
                })

                for condition in CONDITIONS:
                    current = conditions_out[condition]
                    reference_condition = "contact_native" if condition == "contact_roi_pre" else "pre_native"
                    reference_actions = conditions_out[reference_condition]["actions"]
                    reference_features = conditions_out[reference_condition]["features"]
                    row_out = {
                        "case_id": case_id, "training_seed": seed,
                        "initial_state_id": int(row["initial_state_id"]),
                        "selected_group": row["selected_group"], "selection_split": row["split"],
                        "coverage_group": row["coverage_group"],
                        "source_policy": row["source_policy"], "backbone": model_name,
                        "condition": condition, "checkpoint_sha256": checkpoint_hash,
                        "response_reference_condition": reference_condition,
                        "source_reset_state_sha256": row["source_reset_state_sha256"],
                        "pre_image_sha256": row["pre_image_array_sha256"],
                        "contact_image_sha256": row["contact_image_array_sha256"],
                        "pre_state_sha256": row["pre_state_sha256"],
                        "x0_sha256": noise_meta["x0_sha256"],
                        "input_layer16_pre_sha256": pre_info["raw_layer16_sha256"],
                        "input_layer16_contact_sha256": contact_info["raw_layer16_sha256"],
                        "roi_token_count": roi_info["roi_token_count"],
                        "background_token_count": roi_info["background_token_count"],
                        "grid_mapping_status": roi_info["spatial_mapping_status"],
                        "background_token_selection": roi_info["background_token_selection"],
                        **roi_feature_change, **background_feature_change,
                        "native_noop_max_abs_action_error": noop_error,
                        "source_pre_first8_max_abs_error": source_error,
                        "source_pre_parity_pass": source_pass,
                        "pre_action_count": int(row["pre_action_count"]),
                        "contact_action_1based": int(row["contact_action_1based"]),
                        "contact_cube_table_contact_count": int(row["cube_table_contact_count"]),
                        "contact_bottom_clearance_m": float(row["cube_bottom_clearance_m"]),
                        "query_elapsed_seconds": query_elapsed,
                    }
                    row_out.update(action_metrics(reference_actions, current["actions"], "action_delta_vs_reference"))
                    for feature_name in ("lora", "spatial", "context", "condition"):
                        if feature_name in current["features"] and feature_name in reference_features:
                            row_out.update(feature_delta(reference_features[feature_name],
                                                         current["features"][feature_name],
                                                         f"{feature_name}_vs_reference"))
                    action_rows.append(row_out)
                patch_meta[f"{case_id}__{model_name}"] = {
                    "roi_token_indices": roi_info["roi_token_indices"],
                    "background_token_indices": roi_info["background_token_indices"],
                    "grid": roi_info, "pre_processor_tensor_hashes": pre_info["processor_tensor_hashes"],
                    "contact_processor_tensor_hashes": contact_info["processor_tensor_hashes"],
                    "input_ids_sha256": pre_info["input_ids_sha256"],
                    "attention_mask_sha256": pre_info["attention_mask_sha256"],
                }
                del pre_inputs, contact_inputs, pre_tokens, contact_tokens, conditions_out
                torch.cuda.empty_cache()
            del vlm, head
            torch.cuda.empty_cache()

    paired_rows = []
    metadata_by_case = {row["case_id"]: row for row in rows}
    for case_id in sorted({r["case_id"] for r in rows}):
        if x0_hashes[(case_id, "GR00T")] != x0_hashes[(case_id, "Qwen")]:
            raise ValueError(f"Paired backbone queries did not use identical starting noise: {case_id}")
        for condition in CONDITIONS:
            outputs = {}
            for model_name in MODELS:
                key = f"{case_id}__{model_name}__{condition}__actions"
                outputs[model_name] = raw_arrays[key]
            baseline_gap = raw_arrays[f"{case_id}__GR00T__pre_native__actions"] - raw_arrays[
                f"{case_id}__Qwen__pre_native__actions"]
            current_gap = outputs["GR00T"] - outputs["Qwen"]
            gap_change = current_gap - baseline_gap
            source = metadata_by_case[case_id]
            record = {"case_id": case_id, "condition": condition,
                      "training_seed": int(source["training_seed"]),
                      "initial_state_id": int(source["initial_state_id"]),
                      "selected_group": source["selected_group"],
                      "selection_split": source["split"],
                      "source_policy": source["source_policy"],
                      "source_reset_state_sha256": source["source_reset_state_sha256"]}
            for group, section in ACTION_GROUPS.items():
                record[f"gr00t_minus_qwen_{group}_mean"] = float(current_gap[:8, section].mean())
                record[f"gr00t_minus_qwen_{group}_mae"] = float(np.abs(current_gap[:8, section]).mean())
                record[f"gap_change_vs_pre_{group}_signed_mean"] = float(gap_change[:8, section].mean())
                record[f"gap_change_vs_pre_{group}_mae"] = float(np.abs(gap_change[:8, section]).mean())
            record["baseline_gap_first8_mae"] = float(np.abs(baseline_gap[:8]).mean())
            record["current_gap_first8_mae"] = float(np.abs(current_gap[:8]).mean())
            record["gap_change_first8_mae"] = float(np.abs(gap_change[:8]).mean())
            paired_rows.append(record)

    stamp = {
        "schema": "aloha_temporal_feature_patch_inference_v1", "status": "complete",
        "input_manifest_sha256": sha256_file(INPUT_MANIFEST),
        "input_archive_sha256": sha256_file(INPUT_ARCHIVE),
        "input_rows_sha256": sha256_file(INPUT_ROWS),
        "selected_reset_count": manifest["selected_reset_count"],
        "analyzed_physical_reset_count": len({row["source_reset_state_sha256"] for row in rows}),
        "eligible_source_trajectory_count_in_bundle": manifest["eligible_model_trajectory_count"],
        "excluded_source_trajectory_count_in_bundle": manifest["excluded_source_row_count"],
        "source_trajectory_count": len(rows), "query_backbones": list(MODELS),
        "smoke_run": bool(args.smoke),
        "conditions": list(CONDITIONS), "training_performed": False,
        "predicted_actions_executed": False,
        "preprocessing": "Exact data.aloha.dataset.resize_frame to checkpoint ALOHA resolution, then the live frozen backbone processor.",
        "temporal_patch": "For each model, copy the same model's first-contact layer-16 image-token vectors into the prior pre-dispatch image-token tensor at matching spatial positions. Keep pre-dispatch state, fixed task instruction, text tokens, and reconstructed original x0 unchanged.",
        "control": "Replace an equal number of distant background image-token vectors. Include an identity patch, full contact features, and the reverse ROI patch.",
        "token_mapping": "Fail closed unless the one-frame post-merge token grid is verified row-major and has exact valid image-token count; ROI and background pixel boxes must map to equal nonoverlapping token counts.",
        "source_action_parity_tolerance": PARITY_TOLERANCE,
        "paired_backbone_x0_identical_all_cases": True,
        "all_source_policy_pre_queries_passed": bool(source_parity) and all(
            r["passed"] is True for r in source_parity if r["source_model_query"]),
        "all_noop_queries_passed": all(float(r["native_noop_max_abs_action_error"]) <= 1e-7 for r in action_rows),
        "runtime": runtime, "wall_seconds": time.time() - start,
        "limitations": [
            "This is a synthetic layer-16 feature combination, not an observation produced by the frozen VLM.",
            "Token-level changes can show model sensitivity but do not prove a change in simulator pickup success.",
            "Two source trajectories from the same physical reset are not independent reset replicates.",
        ],
    }
    write_csv(OUTPUT_DIR / "per_case_adapter_action_metrics.csv", action_rows)
    write_csv(OUTPUT_DIR / "paired_backbone_action_gap.csv", paired_rows)
    write_csv(OUTPUT_DIR / "source_action_parity.csv", source_parity)
    np.savez_compressed(OUTPUT_DIR / "patched_actions_and_adapter_outputs.npz", **raw_arrays)
    write_json(OUTPUT_DIR / "token_patch_manifest.json", patch_meta)
    write_json(OUTPUT_DIR / "run_manifest.json", stamp)
    print(json.dumps({k: stamp[k] for k in (
        "status", "selected_reset_count", "source_trajectory_count", "conditions",
        "all_source_policy_pre_queries_passed", "all_noop_queries_passed", "wall_seconds")}, indent=2))


if __name__ == "__main__":
    main()
