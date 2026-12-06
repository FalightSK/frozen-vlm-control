"""Verify the complete raw VLM pass and exercise mixed-row CSV serialization on CPU."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.run_aloha_layer16_cube_shift_probe import (  # noqa: E402
    BACKBONES, CONDITIONS, OUT, RAW_VLM_SOURCE, array_hash, feature_effects,
    load_raw_vlm_reuse, sha256_file, write_csv,
)

EXPECTED_FIRST_LOCK_SHA = "3faf5ec4435aa3b827d561e1974ce7cc443e998a18fcffcbbc60ecabcd011645"


def file_record(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def main() -> None:
    old_lock = OUT / "inference_runner_lock.json"
    preserved_lock = OUT / "inference_runner_lock_v1.json"
    if sha256_file(old_lock) != EXPECTED_FIRST_LOCK_SHA:
        raise RuntimeError("First-run runner lock SHA differs from evaluator-approved bytes")
    if preserved_lock.exists():
        if sha256_file(preserved_lock) != EXPECTED_FIRST_LOCK_SHA:
            raise RuntimeError("Preserved v1 runner lock exists with different bytes")
    else:
        shutil.copyfile(old_lock, preserved_lock)

    status_path = RAW_VLM_SOURCE / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    protocol_path = OUT / "protocol_lock.json"
    if (status.get("status") != "failed"
            or status.get("protocol_lock_sha256") != sha256_file(protocol_path)
            or status.get("training_performed") is not False
            or status.get("predicted_actions_executed") is not False):
        raise RuntimeError("First-run status is not the expected failed, no-training/no-action record")
    if "dict contains fields not in fieldnames" not in status.get("error", ""):
        raise RuntimeError("The first-run failure differs from the known CSV schema error")
    if any((RAW_VLM_SOURCE / filename).exists() for filename in (
            "head_path_outputs.npz", "head_path_manifest.csv", "head_path_effects.csv",
            "action_target_geometry.csv", "run_manifest.json")):
        raise RuntimeError("Unexpected downstream head/action outputs exist in the partial run")

    reset_data = json.loads((OUT / "reset_capture_manifest.json").read_text(encoding="utf-8"))
    observations = reset_data["observations"]
    old_lock_data = json.loads(preserved_lock.read_text(encoding="utf-8"))
    archive_path = RAW_VLM_SOURCE / "raw_layer16_features.npz"
    rows_path = RAW_VLM_SOURCE / "raw_layer16_rows.csv"
    receipt_path = OUT / "raw_vlm_reuse_receipt.json"
    prior_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    reuse_lock = {
        "raw_vlm_reuse": {
            "receipt_path": receipt_path.relative_to(ROOT).as_posix(),
            "receipt_sha256": sha256_file(receipt_path),
            "raw_source_lock_sha256": prior_receipt["first_run_lock_sha256"],
            "files": {
            "raw_layer16_features.npz": {"size_bytes": archive_path.stat().st_size,
                                          "sha256": sha256_file(archive_path)},
            "raw_layer16_rows.csv": {"size_bytes": rows_path.stat().st_size,
                                     "sha256": sha256_file(rows_path)},
        }}
    }
    features, rows, grids, arrays = load_raw_vlm_reuse(observations, reuse_lock)
    if len(rows) != 72 or len(arrays) != 360 or len(features) != 72:
        raise RuntimeError("Raw pass did not contain exactly 72 rows / 360 arrays")
    if len(grids) != 12:
        raise RuntimeError(f"Expected a native grid record for 6×2 model/reset groups, got {len(grids)}")

    raw_effects, spatial_rows = feature_effects(features, observations, grids)
    expected_spatial = 6 * 2 * (2 + 1)
    if len(raw_effects) != 72 or len(spatial_rows) != expected_spatial:
        raise RuntimeError(f"Unexpected derived raw output rows: effects={len(raw_effects)}, spatial={len(spatial_rows)}")

    rebuild_dir = RAW_VLM_SOURCE / "cpu_rebuild"
    spatial_path = rebuild_dir / "spatial_response_rows.csv"
    write_csv(spatial_path, spatial_rows)
    with spatial_path.open(newline="", encoding="utf-8") as stream:
        roundtrip = list(csv.DictReader(stream))
    if len(roundtrip) != expected_spatial:
        raise RuntimeError("Actual production CSV serializer failed its mixed-row round trip")
    if not {"directional_order_positive", "cube_swept_region_relative_response_fraction"}.issubset(roundtrip[0]):
        raise RuntimeError("Mixed-row CSV lost fields from one of its spatial row types")

    raw_csv_rows = list(csv.DictReader(rows_path.open(newline="", encoding="utf-8")))
    if len(raw_csv_rows) != 72 or len({(r["case_id"], r["condition"], r["backbone"]) for r in raw_csv_rows}) != 72:
        raise RuntimeError("Raw feature provenance rows are not a complete unique matrix")
    for case in observations:
        for backbone in BACKBONES:
            for condition in CONDITIONS:
                if array_hash(features[(case, condition, backbone)]["tokens"]) != next(
                        row["layer16_feature_sha256"] for row in rows
                        if row["case_id"] == case and row["backbone"] == backbone
                        and row["condition"] == condition):
                    raise RuntimeError(f"Raw tensor/output provenance check failed: {case}/{backbone}/{condition}")

    receipt = {
        "status": "raw_vlm_pass_verified_reusable",
        "created_by": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "first_run_lock_path": preserved_lock.relative_to(ROOT).as_posix(),
        "first_run_lock_sha256": sha256_file(preserved_lock),
        "first_run_source_runner_sha256": old_lock_data["runner"]["sha256"],
        "first_run_status": file_record(status_path),
        "protocol_lock_sha256": sha256_file(protocol_path),
        "raw_vlm_files": {
            "raw_layer16_features.npz": file_record(archive_path),
            "raw_layer16_rows.csv": file_record(rows_path),
            "raw_feature_effects.csv": file_record(RAW_VLM_SOURCE / "raw_feature_effects.csv"),
        },
        "cpu_rebuilt_spatial_csv": file_record(spatial_path),
        "verified": {
            "unique_raw_condition_rows": len(rows), "expected_raw_rows": 72,
            "unique_tensor_arrays": len(arrays), "expected_tensor_arrays": 360,
            "verified_model_reset_native_grid_rows": len(grids),
            "token_and_mask_hashes_recomputed": True,
            "repeat_tokens_masks_ids_attention_bitwise_equal": True,
            "feature_effect_rows_recomputed": len(raw_effects),
            "mixed_spatial_rows_recomputed_and_csv_round_tripped": len(roundtrip),
            "head_or_action_inference_in_first_run": False,
            "training_or_predicted_action_execution": False,
        },
        "model_backbone_rows": {name: sum(row["backbone"] == name for row in rows)
                                for name in BACKBONES},
        "condition_rows_per_backbone": {name: sum(row["condition"] == name for row in rows)
                                        for name in CONDITIONS},
    }
    receipt_path = OUT / "raw_vlm_reuse_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified reusable raw VLM pass: 72 rows, 360 arrays, {len(roundtrip)} mixed CSV rows; "
          f"receipt {sha256_file(receipt_path)}")


if __name__ == "__main__":
    main()
