"""Freeze the code, inputs, runtime, and decision rules for the layer-16 runner."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/analysis/aloha_layer16_cube_shift_probe"
RAW_VLM_SOURCE = OUT / "inference_results_v1"
LOCK_PATH = OUT / "protocol_lock.json"
RUNNER_LOCK_PATH = OUT / "inference_runner_lock_v5.json"
PREVIOUS_RUNNER_LOCK = OUT / "inference_runner_lock_v4.json"
OLDER_RUNNER_LOCK = OUT / "inference_runner_lock_v3.json"
OLDEST_RUNNER_LOCK = OUT / "inference_runner_lock_v2.json"
RAW_SOURCE_RUNNER_LOCK = OUT / "inference_runner_lock_v1.json"
RUNNER = ROOT / "scripts/analysis/run_aloha_layer16_cube_shift_probe.py"
LAUNCHER = ROOT / "scripts/analysis/aloha_layer16_cube_shift_overlay.py"
RAW_AUDIT = ROOT / "scripts/analysis/audit_aloha_layer16_raw_vlm_reuse.py"
PRIOR_PROBE = ROOT / "scripts/analysis/probe_aloha_precontact_action.py"
MATCHED_PROBE = ROOT / "scripts/analysis/probe_aloha_matched_action.py"
PRIOR_OVERLAY = ROOT / "scripts/analysis/probe_aloha_precontact_action_overlay.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(value)
    header = json.dumps((arr.shape, arr.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + arr.tobytes()).hexdigest()


def record(path: Path) -> dict:
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def freeze() -> dict:
    cpu_lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    preflight = json.loads((OUT / "cpu_preflight_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(LOCK_PATH) != preflight["protocol_lock_sha256"]:
        raise RuntimeError("CPU preflight no longer matches protocol_lock.json")
    if cpu_lock["inference_status"] != {
            "run": False, "gpu_slot_approved": False,
            "training_performed": False, "predicted_actions_executed": False}:
        raise RuntimeError("CPU lock already indicates inference or action execution")

    reset_manifest_path = OUT / "reset_capture_manifest.json"
    reset_manifest = json.loads(reset_manifest_path.read_text(encoding="utf-8"))
    observations = reset_manifest["observations"]
    if len(observations) != 6 or len({x["reset_state_sha256"] for x in observations.values()}) != 6:
        raise RuntimeError("Expected six unique physical reset states")
    with np.load(OUT / "flow_noise.npz", allow_pickle=False) as archive:
        noises = {}
        for key in sorted(archive.files):
            if not key.startswith("noise_"):
                raise RuntimeError(f"Unexpected noise key: {key}")
            value = np.asarray(archive[key])
            if value.shape != (16, 14) or value.dtype != np.float32:
                raise RuntimeError(f"Unexpected saved x0 shape/dtype: {key}/{value.shape}/{value.dtype}")
            case_id = key.removeprefix("noise_")
            noises[case_id] = {"shape": list(value.shape), "dtype": value.dtype.str,
                               "array_sha256": array_hash(value)}
    if set(noises) != set(observations):
        raise RuntimeError("Common noise keys do not match six reset observations")

    input_paths = {
        "protocol_lock.json": LOCK_PATH,
        "cpu_preflight_manifest.json": OUT / "cpu_preflight_manifest.json",
        "selection_lock.json": OUT / "selection_lock.json",
        "reset_capture_manifest.json": reset_manifest_path,
        "source_observations.npz": OUT / "source_observations.npz",
        "model_input_images.npz": OUT / "model_input_images.npz",
        "flow_noise.npz": OUT / "flow_noise.npz",
        "render_inputs.csv": OUT / "render_inputs.csv",
        "raw_render_index.csv": OUT / "raw_render_index.csv",
        "controlled_render_contact_sheet.png": OUT / "controlled_render_contact_sheet.png",
        "inference_runner_lock_v1.json": RAW_SOURCE_RUNNER_LOCK,
        "inference_runner_lock_v2.json": OLDEST_RUNNER_LOCK,
        "inference_runner_lock_v3.json": OLDER_RUNNER_LOCK,
        "inference_runner_lock_v4.json": PREVIOUS_RUNNER_LOCK,
        "second_run_status.json": OUT / "inference_results_v2/run_status.json",
        "third_run_status.json": OUT / "inference_results_v3/run_status.json",
        "cross_capture_cpu_smoke.log": OUT / "cross_capture_cpu_smoke.log",
        "raw_vlm_reuse_receipt.json": OUT / "raw_vlm_reuse_receipt.json",
        "first_run_status.json": OUT / "inference_results_v1/run_status.json",
        "first_run_raw_layer16_features.npz": OUT / "inference_results_v1/raw_layer16_features.npz",
        "first_run_raw_layer16_rows.csv": OUT / "inference_results_v1/raw_layer16_rows.csv",
        "first_run_raw_feature_effects.csv": OUT / "inference_results_v1/raw_feature_effects.csv",
        "first_run_partial_spatial_rows.csv": OUT / "inference_results_v1/spatial_response_rows.csv",
        "cpu_rebuilt_spatial_rows.csv": OUT / "inference_results_v1/cpu_rebuild/spatial_response_rows.csv",
    }
    cpu_smoke_dir = OUT / "cpu_head_smoke_v3"
    if not cpu_smoke_dir.is_dir():
        raise RuntimeError("Production-path CPU head smoke is missing")
    for path in cpu_smoke_dir.iterdir():
        if path.is_file():
            input_paths[path.relative_to(OUT).as_posix()] = path
    input_rows = list(csv.DictReader((OUT / "render_inputs.csv").open(newline="", encoding="utf-8")))
    if len(input_rows) != 36:
        raise RuntimeError(f"Expected six controlled conditions per reset, got {len(input_rows)}")
    for row in input_rows:
        path = ROOT / row["model_input_path"]
        if not path.is_file() or sha256_file(path) != row["png_sha256"]:
            raise RuntimeError(f"Rendered model input is missing or changed: {path}")
        input_paths[row["model_input_path"]] = path
    for row in csv.DictReader((OUT / "raw_render_index.csv").open(newline="", encoding="utf-8")):
        path = ROOT / row["raw_camera_path"]
        if not path.is_file() or sha256_file(path) != row["raw_camera_png_sha256"]:
            raise RuntimeError(f"Raw render is missing or changed: {path}")
        input_paths[row["raw_camera_path"]] = path

    runtime_code = [RUNNER, LAUNCHER, RAW_AUDIT,
                    ROOT / "scripts/analysis/smoke_aloha_layer16_head_cpu.py",
                    ROOT / "tests/test_aloha_layer16_cross_capture.py",
                    PRIOR_PROBE, MATCHED_PROBE, PRIOR_OVERLAY,
                    Path(__file__).resolve()]
    pinned_files = {path.relative_to(ROOT).as_posix(): record(path)
                    for path in [*runtime_code, *input_paths.values()]}
    # Include the complete CPU-lock source inventory and model/processor assets.
    for relpath, meta in cpu_lock["source_hashes"].items():
        path = ROOT / relpath
        if path.stat().st_size != meta["size_bytes"] or sha256_file(path) != meta["sha256"]:
            raise RuntimeError(f"Pinned CPU source changed: {relpath}")
        pinned_files[relpath] = record(path)
    for relpath, expected in cpu_lock["pretrained_vlm_and_processor_asset_hashes"].items():
        path = Path(relpath)
        if not path.is_absolute():
            path = ROOT / path
        if sha256_file(path) != expected:
            raise RuntimeError(f"Pinned backbone/processor asset changed: {relpath}")
        pinned_files[path.relative_to(ROOT).as_posix()] = record(path)
    for name, meta in cpu_lock["inference_design"]["checkpoint_hashes"].items():
        path = ROOT / meta["path"]
        if path.stat().st_size != meta["size_bytes"] or sha256_file(path) != meta["sha256"]:
            raise RuntimeError(f"Pinned trained checkpoint changed: {name}")
        pinned_files[meta["path"]] = record(path)

    overlay_path = ROOT / cpu_lock["runtime_overlay"]["prior_verified_lock"]["path"]
    overlay_lock = json.loads(overlay_path.read_text(encoding="utf-8"))
    expected_overlay = cpu_lock["runtime_overlay"]["overlay"]
    if (overlay_lock["transformers_overlay"]["source_root"] != expected_overlay["source_root"]
            or overlay_lock["transformers_overlay"]["transformers_version"] != "4.57.6"
            or overlay_lock["transformers_overlay"]["huggingface_hub_version"] != "0.36.0"):
        raise RuntimeError("Existing verified compatibility overlay differs from CPU lock")
    reuse_receipt_path = OUT / "raw_vlm_reuse_receipt.json"
    reuse_receipt = json.loads(reuse_receipt_path.read_text(encoding="utf-8"))
    if (reuse_receipt.get("status") != "raw_vlm_pass_verified_reusable"
            or reuse_receipt.get("first_run_lock_sha256") != sha256_file(RAW_SOURCE_RUNNER_LOCK)
            or reuse_receipt.get("protocol_lock_sha256") != sha256_file(LOCK_PATH)
            or reuse_receipt["verified"]["unique_raw_condition_rows"] != 72
            or reuse_receipt["verified"]["unique_tensor_arrays"] != 360):
        raise RuntimeError("Raw VLM reuse receipt does not attest the verified first-run archive")
    cpu_smoke_manifest_path = cpu_smoke_dir / "run_manifest.json"
    cpu_smoke_manifest = json.loads(cpu_smoke_manifest_path.read_text(encoding="utf-8"))
    if (cpu_smoke_manifest.get("status") != "cpu_engineering_smoke_complete"
            or cpu_smoke_manifest.get("row_counts") != {
                "raw_layer16_rows": 72, "raw_feature_effects": 72, "spatial_response_rows": 36,
                "head_path_manifest": 72, "head_path_effects": 72,
                "action_target_geometry": 576, "repeat_parity": 12}
            or cpu_smoke_manifest.get("training_performed") is not False
            or cpu_smoke_manifest.get("predicted_actions_executed") is not False):
        raise RuntimeError("Production-path CPU head smoke manifest is incomplete or mislabeled")

    case_rows = []
    for case_id, row in observations.items():
        case_rows.append({
            "case_id": case_id,
            "initial_state_id": int(row["initial_state_id"]),
            "reset_state_sha256": row["reset_state_sha256"],
            "reset_image_sha256": row["reset_image_sha256"],
            "actions_before_observation": 0,
            "x0_noise": noises[case_id],
        })
    lock = {
        "schema": 1,
        "status": "frozen_pending_evaluator_review",
        "purpose": "Fail-closed producer lock for controlled reset-time ALOHA image interventions through native VLM, trained adapter/context, DiT path, and offline target-action geometry.",
        "claim_scope": "Six unique archived reset hashes; descriptive exploratory screen only, not population confirmation or an isolated causal claim about VLM weights.",
        "protocol_lock_path": LOCK_PATH.relative_to(ROOT).as_posix(),
        "protocol_lock_sha256": sha256_file(LOCK_PATH),
        "results_path": "docs/analysis/aloha_layer16_cube_shift_probe/inference_results_v5",
        "runner": {"path": RUNNER.relative_to(ROOT).as_posix(), **record(RUNNER)},
        "launcher": {"path": LAUNCHER.relative_to(ROOT).as_posix(), **record(LAUNCHER)},
        "freeze_script": {"path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
                          **record(Path(__file__).resolve())},
        "pinned_files": pinned_files,
        "raw_vlm_reuse": {
            "source_directory": RAW_VLM_SOURCE.relative_to(ROOT).as_posix(),
            "first_run_status": "VLM-only pass complete; the prior process failed at mixed-schema CSV output before the head/action path.",
            "raw_source_lock_path": RAW_SOURCE_RUNNER_LOCK.relative_to(ROOT).as_posix(),
            "raw_source_lock_sha256": sha256_file(RAW_SOURCE_RUNNER_LOCK),
            "previous_runner_lock_path": PREVIOUS_RUNNER_LOCK.relative_to(ROOT).as_posix(),
            "previous_runner_lock_sha256": sha256_file(PREVIOUS_RUNNER_LOCK),
            "receipt_path": reuse_receipt_path.relative_to(ROOT).as_posix(),
            "receipt_sha256": sha256_file(reuse_receipt_path),
            "files": {
                name: record(OUT / "inference_results_v1" / name)
                for name in ("raw_layer16_features.npz", "raw_layer16_rows.csv")
            },
            "verified_rows": 72,
            "verified_arrays": 360,
            "repeat_parity_verified_cpu": True,
            "no_head_or_action_results_in_first_run": True,
        },
        "runner_repair_cpu_smoke": {
            "second_run_status_path": (OUT / "inference_results_v2/run_status.json").relative_to(ROOT).as_posix(),
            "second_run_status_sha256": sha256_file(OUT / "inference_results_v2/run_status.json"),
            "third_run_status_path": (OUT / "inference_results_v3/run_status.json").relative_to(ROOT).as_posix(),
            "third_run_status_sha256": sha256_file(OUT / "inference_results_v3/run_status.json"),
            "v2_root_cause": "Sampler parity ran with capture hooks already attached, so the native check, explicit parity check, and measured sample each incremented hook counts.",
            "v2_repair": "Run sampler parity first; install capture hooks only around the single saved-noise measurement pass.",
            "v3_root_cause": "The measured helper returns its prediction as `normalized`, while a stale cleanup reference used `normalized_out`.",
            "v3_repair": "Delete the actual returned `normalized` array after storing all outputs.",
            "cpu_test_path": "tests/test_aloha_layer16_cross_capture.py",
            "cpu_test_log_path": (OUT / "cross_capture_cpu_smoke.log").relative_to(ROOT).as_posix(),
            "two_sequential_heads_passed": True,
            "real_six_block_dit": True,
            "three_flow_steps_per_block": True,
            "output_shape_each_head": [2, 3, 6, 32],
            "gpu_used": False,
            "production_path_smoke_script": "scripts/analysis/smoke_aloha_layer16_head_cpu.py",
            "production_path_smoke_manifest": cpu_smoke_manifest_path.relative_to(ROOT).as_posix(),
            "production_path_smoke_manifest_sha256": sha256_file(cpu_smoke_manifest_path),
            "production_path_smoke_checkpoint_specs": cpu_smoke_manifest["head_specs"],
            "production_path_smoke_counts": cpu_smoke_manifest["row_counts"],
            "production_path_smoke_is_not_full_result": cpu_smoke_manifest["manifest_is_not_full_probe_result"],
            "finalizer_status_hash_verified": True,
        },
        "runtime": {
            "launcher": "scripts/analysis/aloha_layer16_cube_shift_overlay.py",
            "overlay_root": expected_overlay["source_root"],
            "transformers": expected_overlay["transformers_version"],
            "huggingface_hub": expected_overlay["huggingface_hub_version"],
            "torch": "2.10.0",
            "deterministic_algorithms": True,
            "cuda_tf32": False,
            "uses_existing_installed_overlay": True,
            "overlay_lock_path": overlay_path.relative_to(ROOT).as_posix(),
            "overlay_lock_sha256": sha256_file(overlay_path),
        },
        "cohort": {
            "independent_unit": "unique reset_state_sha256",
            "reset_count": 6,
            "conditions": ["native", "repeat", "toward", "away", "nuisance_toward", "nuisance_away"],
            "selection_rule": "First six unique reset hashes in ascending ID after cumulative exclusion; no outcome/progress filter; fixed reset observation before action 1.",
            "rows": case_rows,
            "output_expected_counts": {
                "raw_vlm_condition_rows": 72,
                "head_condition_rows": 648,
                "action_fk_rows": 5184,
                "repeat_parity_groups": 12,
            },
        },
        "inference_matrix": {
            "backbones": ["GR00T", "Qwen"],
            "training_seeds": [3, 4, 5],
            "checkpoint_epochs": [25, 125, 250],
            "checkpoint_count": 18,
            "per_head_batch_size": 36,
            "common_x0": "Same per-reset float32 (16,14) tensor for every condition, backbone, training seed, and checkpoint epoch; hashes are fixed in cohort rows.",
            "action_output": "16x14 absolute targets denormalized with the checkpoint's exact action statistics; first eight target states mapped offline with the locked ALOHA FK/actuator clipping implementation.",
            "decoder_path_capture": "For each DiT cross-attention block and flow step, store mean token-axis output of the block cross-attention module; these are hidden activations, not attention weights.",
        },
        "aggregation_and_descriptive_screens": {
            "raw_layer16": "Within each backbone/reset/direction, valid-image-token relative L2 from native must exceed the paired nuisance response for both signs on at least 5 of 6 unique reset hashes.",
            "spatial": "Only after verified one-frame post-merge token grid, exact token count, no center crop, and <=20% grid/input aspect error; centroid order dot camera-projected away-to-toward vector must be positive on >=5/6 mapped reset hashes. No token-grid assertion if any gate fails.",
            "action_primary_checkpoint": 250,
            "action_per_reset_aggregation": "At checkpoint epoch 250, take the median of the three training-seed projections separately for each reset/backbone/condition; shift projection must exceed max(0, matched-nuisance projection) for both signed directions.",
            "action_screen": "Both signed shift screens must pass on >=5 of 6 unique reset hashes per backbone. Epochs 25 and 125 are descriptive trajectory anchors and are not used in this primary action screen.",
            "repeat": "Layer-16 tensors/masks and all adapter/context/global-condition/cross-attention-output/action tensors for repeat must be bitwise equal to native; any mismatch fails the deterministic probe.",
            "statistics": "No p-values, sign test, or cross-backbone feature-axis cosine/MSE. Six physical reset hashes are the sole independent units; other rows are repeated measures.",
        },
        "execution_guards": {
            "allowed": "Forward inference and offline kinematics only.",
            "forbidden": ["training", "optimizer step", "predicted action execution", "MuJoCo stepping of predicted actions"],
            "gpu_execution_requires_flag": "--gpu-slot-approved",
            "parent_authorized_bounded_query": True,
            "evaluator_review_required_before_run": True,
        },
        "expected_files": [
            "raw_layer16_features.npz", "raw_layer16_rows.csv", "raw_feature_effects.csv",
            "spatial_response_rows.csv", "head_path_outputs.npz", "head_path_manifest.csv",
            "head_path_effects.csv", "action_target_geometry.csv", "summary.json",
            "repeat_parity.json", "report.md", "run_manifest.json",
        ],
    }
    RUNNER_LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if not args.freeze:
        parser.error("use --freeze to create the exact inference runner lock")
    lock = freeze()
    print(f"Frozen runner lock {sha256_file(RUNNER_LOCK_PATH)} with {len(lock['pinned_files'])} pinned files")


if __name__ == "__main__":
    main()
