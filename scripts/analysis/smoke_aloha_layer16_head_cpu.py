"""Exercise production head, geometry, gates, writers, and manifest on CPU only."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis import run_aloha_layer16_cube_shift_probe as probe  # noqa: E402

OUT = probe.OUT
SMOKE = OUT / "cpu_head_smoke_v3"
CASE_IDS = [f"reset_{index:02d}_id_{start}"
            for index, start in enumerate((10002, 10011, 10013, 10018, 10026, 10029), 1)]
HEAD_SPECS = [("GR00T", 3, 250), ("Qwen", 3, 250)]


def load_locked_inputs():
    lock = json.loads((OUT / "protocol_lock.json").read_text(encoding="utf-8"))
    reset_meta = json.loads((OUT / "reset_capture_manifest.json").read_text(encoding="utf-8"))
    observations = reset_meta["observations"]
    if list(sorted(observations)) != sorted(CASE_IDS):
        raise RuntimeError("CPU head smoke expects the exact six locked reset cases")
    receipt_path = OUT / "raw_vlm_reuse_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    archive_path = OUT / "inference_results_v1/raw_layer16_features.npz"
    rows_path = OUT / "inference_results_v1/raw_layer16_rows.csv"
    reuse_lock = {"raw_vlm_reuse": {
        "receipt_path": receipt_path.relative_to(ROOT).as_posix(),
        "receipt_sha256": probe.sha256_file(receipt_path),
        "raw_source_lock_sha256": receipt["first_run_lock_sha256"],
        "files": {
            "raw_layer16_features.npz": {"size_bytes": archive_path.stat().st_size,
                                          "sha256": probe.sha256_file(archive_path)},
            "raw_layer16_rows.csv": {"size_bytes": rows_path.stat().st_size,
                                     "sha256": probe.sha256_file(rows_path)},
        },
    }}
    features, raw_rows, grids, _ = probe.load_raw_vlm_reuse(observations, reuse_lock)
    with np.load(OUT / "source_observations.npz", allow_pickle=False) as archive:
        source_arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
    with np.load(OUT / "model_input_images.npz", allow_pickle=False) as archive:
        model_images = {key: np.asarray(archive[key]).copy() for key in archive.files}
    with np.load(OUT / "flow_noise.npz", allow_pickle=False) as archive:
        noises = {key.removeprefix("noise_"): np.asarray(archive[key]).copy()
                  for key in archive.files}
    return lock, observations, source_arrays, model_images, noises, features, raw_rows, grids


def csv_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def main() -> None:
    if SMOKE.exists() and any(SMOKE.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing CPU smoke outputs: {SMOKE}")
    SMOKE.mkdir(parents=True, exist_ok=True)
    probe.RESULTS = SMOKE
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    lock, observations, source, model_images, noises, features, raw_rows, grids = load_locked_inputs()
    raw_effects, spatial_rows = probe.feature_effects(features, observations, grids)
    outputs, head_rows, head_effects, geometry_rows, repeats = probe.run_head_batches(
        lock, observations, source, model_images, noises, features,
        torch.device("cpu"), torch, head_specs=HEAD_SPECS, selected_cases=CASE_IDS)
    summary = probe.summarize(features, observations, raw_effects, spatial_rows,
                              head_effects, head_rows, repeats, grids, lock)

    shutil.copyfile(OUT / "inference_results_v1/raw_layer16_features.npz",
                    SMOKE / "raw_layer16_features.npz")
    probe.write_csv(SMOKE / "raw_layer16_rows.csv", raw_rows)
    probe.write_csv(SMOKE / "raw_feature_effects.csv", raw_effects)
    probe.write_csv(SMOKE / "spatial_response_rows.csv", spatial_rows)
    probe.write_csv(SMOKE / "head_path_manifest.csv", head_rows)
    probe.write_csv(SMOKE / "head_path_effects.csv", head_effects)
    probe.write_csv(SMOKE / "action_target_geometry.csv", geometry_rows)
    probe.write_csv(SMOKE / "repeat_parity.csv", repeats)
    probe.write_json(SMOKE / "summary_schema_smoke.json", {
        "status": "schema_and_gate_execution_only",
        "summary_status": summary["status"],
        "reset_count": summary["reset_count"],
        "raw_layer16_backbone_rows": len(summary["raw_layer16_summary"]),
        "spatial_backbone_rows": len(summary["spatial_response_summary"]),
        "action_reset_backbone_rows": len(summary["action_direction_summary_epoch250"]),
        "action_values_are_not_final_analysis": True,
        "training_seed_coverage": "one seed per backbone, so action thresholds are not evaluated as the locked 3-seed primary screen",
        "visual_and_summary_gate_functions_called": ["feature_effects", "summarize"],
    })
    expected = {
        "raw_layer16_rows": 72, "raw_feature_effects": 72, "spatial_response_rows": 36,
        "head_path_manifest": 72, "head_path_effects": 72,
        "action_target_geometry": 576, "repeat_parity": 12,
    }
    actual = {name: csv_count(SMOKE / f"{name}.csv") for name in expected}
    if actual != expected or len(outputs) != 72:
        raise RuntimeError(f"Production-schema CPU smoke row counts differ: {actual}")
    if summary["reset_count"] != 6 or len(summary["action_direction_summary_epoch250"]) != 12:
        raise RuntimeError("Visual/summary gate path did not run over the six-reset schema")
    manifest = probe.finalize_run_manifest(SMOKE, "cpu_engineering_smoke_complete", {
        "protocol_lock_sha256": probe.sha256_file(OUT / "protocol_lock.json"),
        "runner_source_sha256": probe.sha256_file(Path(probe.__file__).resolve()),
        "raw_vlm_reuse_receipt_sha256": probe.sha256_file(OUT / "raw_vlm_reuse_receipt.json"),
        "device": "cpu", "head_specs": [list(spec) for spec in HEAD_SPECS],
        "row_counts": actual, "manifest_is_not_full_probe_result": True,
        "training_performed": False, "predicted_actions_executed": False,
        "physical_actions_stepped": False,
    })
    for filename, details in manifest["files"].items():
        path = SMOKE / filename
        if path.stat().st_size != details["size_bytes"] or probe.sha256_file(path) != details["sha256"]:
            raise RuntimeError(f"CPU smoke output manifest hash mismatch: {filename}")
    print(f"CPU production-path smoke passed: {actual}; manifest has {len(manifest['files'])} hashed files")


if __name__ == "__main__":
    main()
