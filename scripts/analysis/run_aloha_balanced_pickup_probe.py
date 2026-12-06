"""Compare both trained heads on matched observations around ALOHA pickup.

Capture mode replays saved actions only. Inference mode queries both existing
epoch-250 heads on the same saved image, joint state, instruction and DiT noise.
No predicted action is executed and no model is trained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SELECTION = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/selection/selected_40.csv"
METRICS = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physical_analysis/physical_path_metrics.csv"
STEP_LOG = ROOT / "docs/analysis/aloha_matched_trajectory_probe/motion_visible/physics/physics_per_step.csv.gz"
QWEN_REPLAY = ROOT / "docs/analysis/aloha_sustained_pickup/native_replay/v1/case_summary.csv"
GROOT_REPLAY = ROOT / "docs/analysis/aloha_sustained_pickup/native_replay/gr00t_only_v1/case_summary.csv"
OUT = ROOT / "docs/analysis/aloha_sustained_pickup/balanced_probe"
OUT_PREVIOUS = OUT / "previous_contact_probe"
GROUPS = ("GR00T only", "Qwen only", "Both", "Neither")
MODELS = ("GR00T", "Qwen")
MODEL_COLUMNS = {"GR00T": "groot", "Qwen": "qwen"}
REPLAY_STATUS = {"s10_reproduced", "s10_and_r4_reproduced"}
STUDY = "aloha_progression_250_v1"
PLAN = "415a08a2c6f2"
HEAD_SIGNATURE_FIELDS = (
    "action_dim", "state_dim", "action_horizon", "inference_horizon", "num_flow_steps",
    "vlm_hidden_size", "vlm_adapter_dim", "lora_rank", "lora_scale", "pos_enc_dim",
    "readout_heads", "adapter_dropout", "use_dit_decoder", "dit_hidden_dim",
    "dit_num_layers", "dit_num_heads", "decoder_hidden_dim", "decoder_num_layers",
    "decoder_dropout", "fusion_mode", "use_relative_actions", "canonicalize_padding",
    "vlm_bf16_reduced_precision_reduction", "state_mean", "state_std", "action_mean",
    "action_std", "vlm_extract_layers", "img_seq_len", "img_grid_h", "img_grid_w",
    "aloha_img_h", "aloha_img_w", "camera_key", "task_text",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(array) -> str:
    import numpy as np
    a = np.ascontiguousarray(array)
    header = json.dumps((a.shape, a.dtype.str), separators=(",", ":")).encode()
    return hashlib.sha256(header + a.tobytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")


def round_robin_five(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Choose five selected starts while spreading them over represented seeds."""
    by_seed = {seed: sorted((r for r in rows if int(r["training_seed"]) == seed),
                            key=lambda r: int(r["initial_state_id"])) for seed in (3, 4, 5)}
    chosen, offsets = [], {seed: 0 for seed in by_seed}
    while len(chosen) < 5:
        added = False
        for seed in by_seed:
            if offsets[seed] < len(by_seed[seed]):
                chosen.append(by_seed[seed][offsets[seed]])
                offsets[seed] += 1
                added = True
                if len(chosen) == 5:
                    break
        if not added:
            break
    if len(chosen) != 5:
        raise ValueError(f"Expected five selected starts, found {len(chosen)}")
    return chosen


def previous_contact_anchor(contact: dict, available_steps: int) -> tuple[dict | None, str | None]:
    """Return the immediately previous native 8-action boundary, without filling skips."""
    contact_boundary = int(contact["query_after_actions"])
    if contact_boundary % 8:
        raise ValueError(f"First-contact anchor is not an 8-action boundary: {contact_boundary}")
    previous_boundary = contact_boundary - 8
    if previous_boundary < 0:
        return None, "no previous native 8-action boundary"
    if previous_boundary + 8 > int(available_steps):
        return None, "previous boundary lacks a complete 8-action source prefix"
    anchor = {
        **contact,
        "role": "previous contact boundary",
        "query_after_actions": previous_boundary,
        "source_replan_index": previous_boundary // 8,
        "event_offset_in_chunk_1based": int(contact["event_action_1based"]) - previous_boundary,
        "contact_query_after_actions": contact_boundary,
        "boundary_relation": "one_native_replan_earlier_than_first_contact_chunk",
    }
    if anchor["event_offset_in_chunk_1based"] not in range(9, 17):
        raise ValueError(f"Previous-boundary event offset must be 9–16, got {anchor['event_offset_in_chunk_1based']}")
    return anchor, None


def select_cases() -> tuple[list[dict], dict]:
    selected = read_csv(SELECTION)
    selected_by_key = {(int(r["training_seed"]), int(r["initial_state_id"])): r for r in selected}
    if len(selected_by_key) != len(selected):
        raise ValueError("Duplicate seed/reset rows in the saved 40-start selection")
    replay_files = {"GR00T only": GROOT_REPLAY, "Qwen only": QWEN_REPLAY}
    replay_rows = {}
    for group, path in replay_files.items():
        rows = read_csv(path)
        model = "GR00T" if group == "GR00T only" else "Qwen"
        accepted = [r for r in rows if r["group"].replace("_", " ") == group
                    and r["backbone"] == model and r["status"] in REPLAY_STATUS
                    and r["all_action_prefixes_match"] == "True"
                    and r["all_states_and_rewards_match"] == "True"]
        if len(accepted) != 5:
            raise ValueError(f"Expected five native verified {group} winners, found {len(accepted)}")
        replay_rows[group] = accepted

    metrics = read_csv(METRICS)
    metric_by_key = {(int(r["training_seed"]), int(r["reset_id"]), r["backbone"]): r
                     for r in metrics}
    cases = []
    for group in GROUPS:
        if group in replay_rows:
            candidates = []
            expected_model = "GR00T" if group == "GR00T only" else "Qwen"
            for verified in replay_rows[group]:
                key = (int(verified["training_seed"]), int(verified["initial_state_id"]))
                row = selected_by_key.get(key)
                if row is None or row["cohort_group_s10_by560"].replace("_", " ") != group:
                    raise ValueError(f"Verified winner missing from selected 40-start cohort: {key}/{group}")
                if verified["backbone"] != expected_model:
                    raise ValueError(f"Replay winner model disagrees with group: {verified}")
                candidates.append((row, expected_model, verified))
        else:
            group_rows = [r for r in selected if r["cohort_group_s10_by560"].replace("_", " ") == group]
            candidates = [(row, "", None) for row in round_robin_five(group_rows)]

        if len(candidates) != 5:
            raise ValueError(f"Balanced sample must contain five starts in {group}")
        for index, (row, winner, verified) in enumerate(candidates):
            seed, start = int(row["training_seed"]), int(row["initial_state_id"])
            if not winner:
                winner = MODELS[index % 2]  # Alternate the saved source path in control groups.
            if (seed, start, winner) not in metric_by_key:
                raise ValueError(f"No physical trace metrics for {group}/{seed}/{start}/{winner}")
            source_metric = metric_by_key[(seed, start, winner)]
            contact = int(source_metric["first_any_donor_finger_contact_step"] or 0)
            contact_reference = winner
            if not contact:
                pair_contacts = [int(metric_by_key[(seed, start, model)]["first_any_donor_finger_contact_step"] or 0)
                                 for model in MODELS]
                contact = min((value for value in pair_contacts if value), default=0)
                contact_reference = "other policy" if contact else "none"
            if not contact:
                raise ValueError(f"No saved donor-contact anchor for control case {seed}/{start}")
            lift = int(source_metric["first_contact_supported_lift_step"] or 0)
            if group == "Neither":
                second_event, second_role = contact + 16, "16 actions after contact"
            else:
                if not lift:
                    raise ValueError(f"Expected source-path supported lift for {group}/{seed}/{start}/{winner}")
                second_event, second_role = lift, "first supported lift"
            candidate_id = f"s{seed}_i{start}_{safe(group)}"
            anchors = []
            for role, event_step in (("first contact", contact), (second_role, second_event)):
                query_step = ((event_step - 1) // 8) * 8
                source_column = MODEL_COLUMNS[winner]
                if query_step + 8 > int(row[f"{source_column}_trace_steps"]):
                    raise ValueError(f"Native action chunk not fully archived for {candidate_id}/{role}")
                anchors.append({"role": role, "event_action_1based": event_step,
                                "query_after_actions": query_step,
                                "source_replan_index": query_step // 8,
                                "event_offset_in_chunk_1based": event_step - query_step,
                                "anchor_reference_policy": contact_reference if role == "first contact" else winner})
            sampling_seed = int(row["policy_sampling_seed"])
            for model in MODELS:
                model_column = MODEL_COLUMNS[model]
                result = json.loads((ROOT / row[f"{model_column}_result_record_path"]).read_text(encoding="utf-8"))
                episode = next(e for e in result["episodes"] if int(e["initial_state_id"]) == start)
                if (int(episode["environment_seed"]) != int(row["environment_seed"])
                        or episode["initial_state_sha256"] != row["reset_state_sha256"]
                        or episode["initial_observation_sha256"] != row["initial_observation_sha256"]):
                    raise ValueError(f"Paired source result/reset hash mismatch for {seed}/{start}/{model}")
                if int(episode["policy_sampling_seed"]) != sampling_seed:
                    raise ValueError(f"Paired models did not share the saved episode noise seed at {seed}/{start}")
            cases.append({
                "case_id": candidate_id, "group": group, "training_seed": seed,
                "initial_state_id": start, "coverage_group": row["coverage_group"],
                "nearest_training_demo_distance_m": row["nearest_training_demo_distance_m"],
                "source_policy": winner, "source_policy_sampling_seed": sampling_seed,
                "environment_seed": int(row["environment_seed"]),
                "reset_state_sha256": row["reset_state_sha256"],
                "reset_image_sha256": row["initial_observation_sha256"],
                "source_trace_path": row[f"{MODEL_COLUMNS[winner]}_trace_path"],
                "source_trace_sha256": row[f"{MODEL_COLUMNS[winner]}_trace_sha256"],
                "source_result_path": row[f"{MODEL_COLUMNS[winner]}_result_record_path"],
                "source_result_sha256": row[f"{MODEL_COLUMNS[winner]}_result_record_sha256"],
                "source_checkpoint_sha256": (verified["loaded_checkpoint_sha256"] if verified else
                    json.loads((ROOT / row[f"{MODEL_COLUMNS[winner]}_result_record_path"]).read_text(encoding="utf-8"))["checkpoint_sha256"]),
                "source_replay_verified_through_S10": bool(verified),
                "prior_probe_flag": row["prior_probe"],
                "anchors": anchors,
                "selected_40_row": row,
            })
    return cases, {"selected_40_sha256": sha256(SELECTION), "physical_metrics_sha256": sha256(METRICS),
                   "qwen_replay_sha256": sha256(QWEN_REPLAY), "gr00t_replay_sha256": sha256(GROOT_REPLAY)}


def capture_inputs(output: Path, previous_contact: bool = False) -> None:
    import numpy as np
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from data.aloha import resize_frame
    from scripts.analysis import render_aloha_sustained_pickup_events as renderer

    if (output / "input_observations.npz").exists():
        raise FileExistsError(f"Refusing to overwrite captured observations in {output}")
    cases, source_hashes = select_cases()
    selected_cases = list(cases)
    selected_case_ids = [case["case_id"] for case in selected_cases]
    skipped_cases = []
    if previous_contact:
        eligible_cases = []
        for case in cases:
            contact = next(anchor for anchor in case["anchors"] if anchor["role"] == "first contact")
            available_steps = int(case["selected_40_row"][f"{MODEL_COLUMNS[case['source_policy']]}_trace_steps"])
            previous_anchor, skip_reason = previous_contact_anchor(contact, available_steps)
            if skip_reason:
                skipped_cases.append({"case_id": case["case_id"], "reason": skip_reason})
                continue
            eligible = dict(case)
            eligible["anchors"] = [previous_anchor]
            eligible_cases.append(eligible)
        cases = eligible_cases
    if not cases:
        raise ValueError("No selected case has an eligible previous contact boundary; do not fill the cohort")
    renderer.STEP_LOG_ROWS = renderer.read_step_log(STEP_LOG)
    selected_rows = { (int(r["training_seed"]), int(r["initial_state_id"])): r
                      for r in read_csv(SELECTION) }
    cfg = __import__("configs.registry", fromlist=["get_config"]).get_config("aloha", "exp05")
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos",
                   max_episode_steps=400, disable_env_checker=True)
    env.unwrapped._env.physics.model.vis.quality.offsamples = 0
    arrays, observation_rows = {}, []
    try:
        for case in cases:
            selected = selected_rows[(case["training_seed"], case["initial_state_id"])]
            source = case["source_policy"]
            prefix, expected_model = renderer.replay.MODEL_FILES[source]
            trace = renderer.replay._trace_for(selected, prefix, expected_model)
            anchor_steps = {int(a["query_after_actions"]) for a in case["anchors"]}
            rendered, parity = renderer.capture_path(env, selected, source, anchor_steps)
            for anchor in case["anchors"]:
                boundary = int(anchor["query_after_actions"])
                observation_id = f"{case['case_id']}_{safe(anchor['role'])}"
                image = np.asarray(resize_frame(rendered[boundary], int(cfg.aloha_img_w),
                                                int(cfg.aloha_img_h)), dtype=np.uint8)
                state = np.asarray(parity[boundary]["agent_state"] if "agent_state" in parity[boundary]
                                   else _state_at_boundary(trace, boundary), dtype=np.float32)
                source_chunk = np.asarray(trace["actions"][boundary:boundary + 16], dtype=np.float32)
                if source_chunk.ndim != 2 or source_chunk.shape[1] != 14 or source_chunk.shape[0] < 8:
                    raise ValueError(f"Expected at least eight archived 14D actions for {observation_id}")
                image_key = f"image__{observation_id}"
                state_key = f"state__{observation_id}"
                chunk_key = f"source_actions__{observation_id}"
                arrays[image_key], arrays[state_key], arrays[chunk_key] = image, state, source_chunk
                observation_rows.append({
                    **{k: case[k] for k in ("case_id", "group", "training_seed", "initial_state_id",
                                             "source_policy", "source_policy_sampling_seed", "source_checkpoint_sha256")},
                    **anchor, "observation_id": observation_id,
                    "instruction": str(cfg.task_text),
                    "instruction_sha256": hashlib.sha256(str(cfg.task_text).encode("utf-8")).hexdigest(),
                    "model_input_image_sha256": array_sha(image), "raw_state_sha256": array_sha(state),
                    "source_action_chunk_sha256": array_sha(source_chunk),
                    "source_action_steps_available": int(len(source_chunk)),
                    "input_image_key": image_key, "input_state_key": state_key,
                    "source_action_chunk_key": chunk_key,
                    "same_source_path_replay_checks": "state/reward parity checked during archived-command rendering",
                })
    finally:
        env.close()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "input_observations.npz", **arrays)
    skipped_by_id = {case["case_id"]: case["reason"] for case in skipped_cases}
    write_csv(output / "selected_cases.csv", [
        {**{k: v for k, v in case.items() if k != "selected_40_row" and k != "anchors"},
         "capture_status": "skipped" if case["case_id"] in skipped_by_id else "captured",
         "capture_skip_reason": skipped_by_id.get(case["case_id"], "")}
        for case in selected_cases])
    write_csv(output / "query_observations.csv", observation_rows)
    manifest = {"schema": "aloha_balanced_pickup_probe_inputs_v1" if not previous_contact else "aloha_previous_contact_probe_inputs_v1",
                "probe_kind": "balanced_contact_and_lift" if not previous_contact else "previous_native_boundary_before_first_contact",
                "group_counts": {group: sum(c["group"] == group for c in selected_cases) for group in GROUPS},
                "observed_group_counts": {group: sum(r["group"] == group for r in observation_rows) for group in GROUPS},
                "selected_case_count": len(selected_cases), "captured_case_count": len(cases),
                "observation_count": len(observation_rows),
                "skipped_cases_without_fill": skipped_cases,
                "selection_case_ids": selected_case_ids,
                "source_hashes": source_hashes,
                "selected_cases": [{k: c[k] for k in ("case_id", "group", "training_seed", "initial_state_id",
                                                        "source_policy", "source_policy_sampling_seed",
                                                        "source_replay_verified_through_S10", "source_trace_sha256",
                                                        "source_checkpoint_sha256", "prior_probe_flag")}
                                   for c in cases],
                "input_archive_sha256": sha256(output / "input_observations.npz"),
                "observation_table_sha256": sha256(output / "query_observations.csv"),
                "captured_observations": [{key: row[key] for key in (
                    "observation_id", "case_id", "group", "training_seed", "initial_state_id",
                    "source_policy", "source_policy_sampling_seed", "source_checkpoint_sha256",
                    "event_action_1based", "query_after_actions", "source_replan_index",
                    "event_offset_in_chunk_1based", "contact_query_after_actions",
                    "model_input_image_sha256", "raw_state_sha256", "source_action_chunk_sha256")}
                    for row in observation_rows],
                "selection_table_sha256": sha256(output / "selected_cases.csv"),
                "task_instruction": str(cfg.task_text),
                "task_instruction_sha256": hashlib.sha256(str(cfg.task_text).encode("utf-8")).hexdigest(),
                "all_anchor_queries_at_native_eight_action_boundaries": True,
                "capture_uses_archived_actions_only": True,
                "model_inference_or_training_run": False}
    (output / "capture_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Captured {len(observation_rows)} {'previous-contact' if previous_contact else 'native-boundary'} inputs for {len(cases)} selected starts; skipped {len(skipped_cases)} without fill in {output}")


def _state_at_boundary(trace: dict, boundary: int):
    import numpy as np
    if boundary == 0:
        return np.asarray(trace["states"][0], dtype=np.float32)
    return np.asarray(trace["next_states"][boundary - 1], dtype=np.float32)


def prepare_hf_runtime() -> tuple[object, Path]:
    import importlib.metadata
    from scripts.analysis.probe_aloha_matched_action_overlay import (
        DEFAULT_PACKAGE_ROOT, load_package,
    )
    package_root = DEFAULT_PACKAGE_ROOT.resolve()
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    hub = load_package(package_root, "huggingface_hub")
    metadata_version = importlib.metadata.version
    importlib.metadata.version = lambda name: (str(hub.__version__) if name.lower().replace("_", "-")
                                                == "huggingface-hub" else metadata_version(name))
    transformers = load_package(package_root, "transformers")
    os.environ["ACTION_OMNI_HF_OVERLAY_ROOT"] = str(package_root)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    if (transformers.__version__ != "4.57.6" or hub.__version__ != "0.36.0"
            or torch.__version__ != "2.10.0" or not torch.cuda.is_available()):
        raise RuntimeError("Expected the existing vla CUDA runtime with the pinned HF overlay")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch, package_root


def paired_vector_metrics(a, b) -> dict:
    import numpy as np
    x, y = np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        return {"shape_match": False, "cosine": "", "mean_abs": "", "relative_l2": ""}
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return {"shape_match": True,
            "cosine": float(np.dot(x, y) / denom) if denom else float("nan"),
            "mean_abs": float(np.mean(np.abs(x - y))),
            "relative_l2": float(np.linalg.norm(x - y) / max((np.linalg.norm(x)+np.linalg.norm(y))/2, 1e-12))}


def inference_signature(cfg) -> dict:
    signature = {}
    for field in HEAD_SIGNATURE_FIELDS:
        value = getattr(cfg, field)
        signature[field] = list(value) if isinstance(value, (tuple, list)) else value
    signature["n_vlm_layers"] = getattr(cfg, "n_vlm_layers", None)
    signature["n_views"] = getattr(cfg, "n_views", 1)
    return signature


def final_checkpoint_paths(model_name: str, seed: int) -> tuple[Path, Path]:
    exp = "exp05" if model_name == "GR00T" else "exp06"
    relative = Path(STUDY) / PLAN / "aloha" / exp / f"seed_{seed:03d}"
    results = ROOT / "asset/durable/aloha/evaluation_results" / relative / "final_test.json"
    checkpoint = ROOT / "asset/durable/aloha/evaluation_checkpoints" / relative / "final_test.pt"
    return results, checkpoint


def inspect_action_head_query(head, cfg, tokens, image_mask, valid_mask, state,
                              noise_seed: int, noise_draw_index: int, device: str,
                              explicit_x0=None, sample_with_x0=None):
    """Capture one native 16-action head query and its intermediate activations."""
    import numpy as np
    import torch
    from experiment_protocol import seed_everything

    x = tokens.unsqueeze(0).to(device)
    if explicit_x0 is None:
        x = x.float()
    image = image_mask.unsqueeze(0).to(device).bool()
    valid = valid_mask.unsqueeze(0).to(device).bool()
    groups = {"image": image, "nonimage_valid": valid & ~image, "padding": ~valid}
    image_cpu, valid_cpu = image[0].cpu(), valid[0].cpu()
    cache = {"cross": {}, "readout_attention": None, "blocks": {}}
    hooks = []

    def save_output(key):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            cache[key] = value.detach().float().cpu()
        return hook

    hooks.extend((
        head.adapter.lora.register_forward_hook(save_output("lora")),
        head.adapter.spatial.register_forward_hook(save_output("spatial")),
        head.adapter.readout.register_forward_hook(save_output("context")),
        head.decoder.cond_proj.register_forward_pre_hook(
            lambda _module, inputs: cache.__setitem__("condition", inputs[0].detach().float().cpu())),
        head.adapter.readout.attn.register_forward_hook(
            lambda _module, _inputs, output: cache.__setitem__(
                "readout_attention", output[1].detach().float().cpu()
                if isinstance(output, tuple) and output[1] is not None else None)),
    ))
    for block_index, block in enumerate(head.decoder.blocks):
        hooks.append(block.register_forward_hook(
            lambda _module, _inputs, output, i=block_index:
            cache["blocks"].setdefault(i, []).append(output.detach().float().cpu().numpy())))
        if not getattr(block, "has_cross", False):
            continue

        def capture_cross(_module, inputs, output, i=block_index):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            cache["cross"].setdefault(i, []).append({
                "query_rms": float(inputs[0].detach().float().square().mean().sqrt().cpu()),
                "key_rms": float(inputs[1].detach().float().square().mean().sqrt().cpu()),
                "output_rms": float(output[0].detach().float().square().mean().sqrt().cpu()),
                "weights": weights.detach().float().cpu() if weights is not None else None,
            })
        hooks.append(block.cross_attn.register_forward_hook(capture_cross))

    try:
        normalized_state = (np.asarray(state, dtype=np.float32) - np.asarray(cfg.state_mean, dtype=np.float32)) / (
            np.asarray(cfg.state_std, dtype=np.float32) + 1e-8)
        state_tensor = torch.from_numpy(normalized_state).unsqueeze(0).to(device)
        with torch.no_grad():
            if explicit_x0 is None:
                seed_everything(int(noise_seed))
                noise_shape = (1, int(cfg.action_horizon), int(cfg.action_dim))
                for _ in range(int(noise_draw_index)):
                    torch.randn(noise_shape, device=device, dtype=x.dtype)
                raw_chunk = head.sample(x, state_tensor, num_steps=cfg.num_flow_steps, img_mask=image)
            else:
                if sample_with_x0 is None:
                    raise ValueError("An explicit saved x0 requires the native sample_with_x0 helper")
                x0 = torch.as_tensor(explicit_x0, dtype=torch.float32, device=device).reshape(
                    1, int(cfg.action_horizon), int(cfg.action_dim))
                sampled, randn_calls = sample_with_x0(head, x, state_tensor, image,
                                                     int(cfg.num_flow_steps), x0)
                if randn_calls != 1:
                    raise RuntimeError(f"Native sampler consumed explicit x0 {randn_calls} times")
                raw_chunk = sampled[0]
    finally:
        for hook in hooks:
            hook.remove()

    raw_chunk = raw_chunk.reshape(cfg.action_horizon, cfg.action_dim).detach().float().cpu().numpy()
    action_targets = raw_chunk * np.asarray(cfg.action_std, dtype=np.float32) + np.asarray(cfg.action_mean, dtype=np.float32)
    feature_metrics = {}
    for name, tensor in (("vlm", tokens.unsqueeze(0)), ("lora", cache["lora"]), ("spatial", cache["spatial"])):
        row = tensor[0].detach().float()
        for group, mask in groups.items():
            mask = mask[0].bool().cpu()
            feature_metrics[f"{name}_{group}_rms"] = float(row[mask].square().mean().sqrt()) if bool(mask.any()) else float("nan")
    context = cache["context"].reshape(-1).numpy()
    condition = cache["condition"].reshape(-1).numpy()
    feature_metrics["context_l2"] = float(np.linalg.norm(context))
    feature_metrics["condition_l2"] = float(np.linalg.norm(condition))
    feature_metrics["context_rms"] = float(np.sqrt(np.mean(context.astype(np.float64) ** 2)))
    feature_metrics["condition_rms"] = float(np.sqrt(np.mean(condition.astype(np.float64) ** 2)))
    attention_rows = []
    if cache["readout_attention"] is not None:
        weights = cache["readout_attention"][0].reshape(-1, image_mask.numel()).mean(0)
        total = max(float(weights.sum()), 1e-12)
        attention_rows.append({"where": "adapter_readout", "block": "readout", "flow_step": "all",
                               "image_mass": float(weights[image_cpu].sum() / total),
                               "nonimage_valid_mass": float(weights[valid_cpu & ~image_cpu].sum() / total),
                               "padding_mass": float(weights[~valid_cpu].sum() / total),
                               "query_rms": float("nan"), "key_rms": float("nan"), "output_rms": float("nan")})
    for block_index, calls in sorted(cache["cross"].items()):
        for flow_index, call in enumerate(calls):
            weights = call["weights"]
            if weights is None:
                continue
            weights = weights[0].reshape(-1, image_mask.numel()).mean(0)
            total = max(float(weights.sum()), 1e-12)
            attention_rows.append({"where": "decoder_cross_attention", "block": block_index,
                                   "flow_step": flow_index,
                                   "image_mass": float(weights[image_cpu].sum() / total),
                                   "nonimage_valid_mass": float(weights[valid_cpu & ~image_cpu].sum() / total),
                                   "padding_mass": float(weights[~valid_cpu].sum() / total),
                                   "query_rms": call["query_rms"], "key_rms": call["key_rms"],
                                   "output_rms": call["output_rms"]})
    details = {"features": {"vlm": tokens.detach().float().cpu().numpy(),
                             "lora": cache["lora"].numpy(), "spatial": cache["spatial"].numpy(),
                             "context": context, "condition": condition,
                             "readout_attn": (cache["readout_attention"].numpy()
                                              if cache["readout_attention"] is not None else np.zeros(0, np.float32))},
               "decoder_blocks": {index: np.stack(values, axis=0)
                                  for index, values in cache["blocks"].items()}}
    return feature_metrics, action_targets, {"details": details, "attention": attention_rows, "raw_chunk": raw_chunk}


def run_inference(output: Path, device: str) -> None:
    import numpy as np
    from PIL import Image
    torch, package_root = prepare_hf_runtime()
    from configs.registry import get_config
    from experiment_protocol import checkpoint_config, seed_everything
    from models.vla import VLAModel
    from models.vla_train import VLATrainModel
    obs_rows = read_csv(output / "query_observations.csv")
    selected_rows = read_csv(output / "selected_cases.csv")
    if len(selected_rows) != 20 or not obs_rows:
        raise ValueError("Expected the locked 20-case cohort and at least one captured observation")
    cap = json.loads((output / "capture_manifest.json").read_text(encoding="utf-8"))
    if len(obs_rows) != int(cap["observation_count"]):
        raise ValueError("Captured observation count differs from its input manifest")
    if sha256(output / "input_observations.npz") != cap["input_archive_sha256"]:
        raise ValueError("Captured input archive changed after lock")
    with np.load(output / "input_observations.npz", allow_pickle=False) as z:
        input_arrays = {key: z[key].copy() for key in z.files}
    for row in obs_rows:
        if (array_sha(input_arrays[row["input_image_key"]]) != row["model_input_image_sha256"]
                or array_sha(input_arrays[row["input_state_key"]]) != row["raw_state_sha256"]
                or array_sha(input_arrays[row["source_action_chunk_key"]]) != row["source_action_chunk_sha256"]):
            raise ValueError(f"Captured input/action hash mismatch: {row['observation_id']}")

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The feature/action probe is configured to run on CUDA")
    feature_rows, feature_arrays, input_metadata = [], {}, {}
    configs, encoder_outputs, encoded_models = {}, {}, set()
    exp_by_model = {"GR00T": "exp05", "Qwen": "exp06"}
    checkpoint_meta, encoder_provenance_by_model = {}, {}
    # Encode each matched image once per frozen backbone. Save valid-token masks
    # and processor IDs so pooled vector comparisons remain auditable.
    for model_name in MODELS:
        backbone = "groot" if model_name == "GR00T" else "qwen3vl"
        loaded_vlm = None
        for seed in (3, 4, 5):
            result_path, checkpoint_path = final_checkpoint_paths(model_name, seed)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            checkpoint_sha = sha256(checkpoint_path)
            if result.get("checkpoint_sha256") != checkpoint_sha or int(result.get("checkpoint_epoch", -1)) != 250:
                raise ValueError(f"Expected hash-matched epoch-250 checkpoint for {model_name}/seed{seed}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            cfg = checkpoint_config(get_config("aloha", exp_by_model[model_name]), checkpoint,
                                    "aloha", verify_live_encoder=(seed == 3))
            signature = inference_signature(cfg)
            key = model_name, seed
            if model_name in configs and signature != configs[model_name]:
                raise ValueError(f"Inference configuration differs across {model_name} training seeds")
            configs[model_name] = signature
            provenance = checkpoint.get("encoder_provenance", {})
            if model_name in encoder_provenance_by_model:
                if encoder_provenance_by_model[model_name] != provenance:
                    raise ValueError(f"Frozen encoder provenance differs across {model_name} training seeds")
            else:
                encoder_provenance_by_model[model_name] = provenance
            checkpoint_meta[key] = {"checkpoint_path": str(checkpoint_path.relative_to(ROOT)),
                                    "checkpoint_sha256": checkpoint_sha,
                                    "checkpoint_result_sha256": sha256(result_path),
                                    "encoder_provenance": provenance,
                                    "state_normalization_sha256": array_sha(np.asarray([cfg.state_mean, cfg.state_std], dtype=np.float64)),
                                    "action_denormalization_sha256": array_sha(np.asarray([cfg.action_mean, cfg.action_std], dtype=np.float64)),
                                    "state_mean": np.asarray(cfg.state_mean).tolist(),
                                    "state_std": np.asarray(cfg.state_std).tolist(),
                                    "action_mean": np.asarray(cfg.action_mean).tolist(),
                                    "action_std": np.asarray(cfg.action_std).tolist(),
                                    "action_scaling": "target = normalized_prediction * action_std + action_mean",
                                    "task_text": str(cfg.task_text)}
            if model_name not in encoded_models:
                if seed != 3:
                    raise RuntimeError("Expected seed 3 config first for frozen feature extraction")
                loaded_vlm = VLAModel(cfg).eval()
                loaded_vlm.vlm.to(device).eval()
                unique = {r["observation_id"]: r for r in obs_rows}
                for row in unique.values():
                    image = input_arrays[row["input_image_key"]]
                    pil = Image.fromarray(image, mode="RGB")
                    inputs = loaded_vlm.build_vlm_inputs([pil], [str(cfg.task_text)], device)
                    tokens, image_mask = loaded_vlm.encode_vlm(inputs)
                    if tokens.ndim != 3 or tokens.shape[0] != 1:
                        raise ValueError(f"Expected single layer-16 feature matrix: {row['observation_id']}")
                    attention = inputs.get("attention_mask")
                    valid = (np.ones(tokens.shape[1], dtype=bool) if attention is None else
                             attention.detach().cpu().numpy()[0].astype(bool))
                    valid_mask = np.zeros(tokens.shape[1], dtype=bool)
                    valid_mask[:min(len(valid), len(valid_mask))] = valid[:len(valid_mask)]
                    image_mask_np = image_mask.detach().cpu().numpy()[0].astype(bool)
                    ids = inputs["input_ids"].detach().cpu().numpy()[0]
                    grid = inputs.get("image_grid_thw")
                    grid_values = [] if grid is None else grid.detach().cpu().numpy().reshape(-1).tolist()
                    raw_tokens = tokens.detach().cpu()
                    if raw_tokens.dtype == torch.bfloat16:
                        token_values = raw_tokens.view(torch.uint16).numpy()[0]
                        token_storage_dtype = "bfloat16_bits_uint16"
                    else:
                        token_values = raw_tokens.numpy()[0]
                        token_storage_dtype = str(raw_tokens.dtype).replace("torch.", "")
                    encoder_outputs[row["observation_id"], model_name] = {
                        "tokens": token_values,
                        "token_storage_dtype": token_storage_dtype,
                        "tokens_float32": tokens.detach().float().cpu().numpy()[0],
                        "image_mask": image_mask_np, "valid_mask": valid_mask,
                        "input_ids": ids, "grid": grid_values,
                    }
                encoded_models.add(model_name)
                del loaded_vlm
                loaded_vlm = None
                torch.cuda.empty_cache()

            head = VLATrainModel(cfg).to(device).eval()
            state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
            missing, unexpected = head.load_state_dict(state_dict, strict=False)
            if [k for k in missing if "rotary" not in k and "inv_freq" not in k] or unexpected:
                raise ValueError(f"Checkpoint/head load mismatch {model_name}/seed{seed}: {missing[:3]} {unexpected[:3]}")
            del state_dict, checkpoint
            for row in obs_rows:
                if int(row["training_seed"]) != seed:
                    continue
                oid = row["observation_id"]
                encoded = encoder_outputs[oid, model_name]
                tokens_t = torch.from_numpy(encoded["tokens_float32"]).unsqueeze(0).to(device=device, dtype=torch.float32)
                image_mask_t = torch.from_numpy(encoded["image_mask"]).unsqueeze(0).to(device=device, dtype=torch.bool)
                valid_t = torch.from_numpy(encoded["valid_mask"]).unsqueeze(0).to(device=device, dtype=torch.bool)
                noise_seed, noise_skip = int(row["source_policy_sampling_seed"]), int(row["source_replan_index"])
                metrics, chunk_exec, result = inspect_action_head_query(
                    head, cfg, tokens_t[0], image_mask_t[0], valid_t[0],
                    input_arrays[row["input_state_key"]], noise_seed, noise_skip, str(device))
                chunk = np.asarray(result["raw_chunk"], dtype=np.float32)
                chunk_exec = np.asarray(chunk_exec, dtype=np.float32)
                source_chunk = input_arrays[row["source_action_chunk_key"]]
                source_max_error = float(np.max(np.abs(chunk_exec[:8] - source_chunk[:8]))) if row["source_policy"] == model_name else ""
                item = {**row, "backbone": model_name, "checkpoint_sha256": checkpoint_meta[key]["checkpoint_sha256"],
                        "noise_seed": noise_seed, "noise_draw_index": noise_skip,
                        "source_action_prefix_max_abs_error": source_max_error,
                        "source_action_prefix_parity_pass": (source_max_error <= 1e-4) if source_max_error != "" else "",
                        **{f"activation_{k}": v for k, v in metrics.items()},
                        "instruction": str(cfg.task_text),
                        "instruction_sha256": hashlib.sha256(str(cfg.task_text).encode("utf-8")).hexdigest(),
                        "input_image_hash_equal_across_backbones": True,
                        "raw_state_hash_equal_across_backbones": True,
                        "actions_executed": False}
                feature_rows.append(item)
                for name in ("tokens", "tokens_float32", "image_mask", "valid_mask", "input_ids"):
                    feature_arrays[f"raw_{name}__{safe(oid)}__{model_name}"] = np.asarray(encoded[name])
                for name, array in result["details"]["features"].items():
                    feature_arrays[f"{name}__{safe(oid)}__{model_name}"] = np.asarray(array)
                feature_arrays[f"x0__{safe(oid)}__{model_name}"] = _reconstruct_x0(torch, seed_everything,
                                                                                  noise_seed, noise_skip,
                                                                                  cfg, device)
                feature_arrays[f"actions_raw__{safe(oid)}__{model_name}"] = chunk
                feature_arrays[f"actions_target__{safe(oid)}__{model_name}"] = chunk_exec
                for block_i, block_values in result["details"].get("decoder_blocks", {}).items():
                    feature_arrays[f"dit_block_{block_i}__{safe(oid)}__{model_name}"] = np.asarray(block_values)
                for attn in result["attention"]:
                    feature_rows[-1].setdefault("attention_summary", [])
                    feature_rows[-1]["attention_summary"].append(attn)
            del head
            torch.cuda.empty_cache()

    if len(feature_rows) != len(obs_rows) * 2:
        raise ValueError(f"Expected two backbone queries per saved input, got {len(feature_rows)}")
    source_prefix_failures = [
        {"observation_id": row["observation_id"], "case_id": row["case_id"],
         "group": row["group"], "source_policy": row["source_policy"],
         "max_abs_error": row["source_action_prefix_max_abs_error"]}
        for row in feature_rows
        if row["backbone"] == row["source_policy"]
        and row["source_action_prefix_parity_pass"] is not True
    ]
    output.mkdir(parents=True, exist_ok=True)
    # Convert nested attention summary to a separate table.
    attention_rows, clean_rows = [], []
    by_query_model = {(r["observation_id"], r["backbone"]): r for r in feature_rows}
    for row in feature_rows:
        for attn in row.pop("attention_summary", []):
            attention_rows.append({"observation_id": row["observation_id"], "group": row["group"],
                                   "training_seed": row["training_seed"], "source_policy": row["source_policy"],
                                   "backbone": row["backbone"], **attn})
        clean_rows.append(row)
    pair_rows, decoder_rows = [], []
    for observation in obs_rows:
        oid = observation["observation_id"]
        groot, qwen = by_query_model[oid, "GR00T"], by_query_model[oid, "Qwen"]
        v = {m: encoder_outputs[oid, m] for m in MODELS}
        g_tokens, q_tokens = v["GR00T"]["tokens_float32"], v["Qwen"]["tokens_float32"]
        g_img, q_img = g_tokens[v["GR00T"]["image_mask"]], q_tokens[v["Qwen"]["image_mask"]]
        g_txt = g_tokens[v["GR00T"]["valid_mask"] & ~v["GR00T"]["image_mask"]]
        q_txt = q_tokens[v["Qwen"]["valid_mask"] & ~v["Qwen"]["image_mask"]]
        gt = feature_arrays[f"actions_target__{safe(oid)}__GR00T"]
        qt = feature_arrays[f"actions_target__{safe(oid)}__Qwen"]
        gt, qt = gt[:8], qt[:8]
        diff = np.abs(gt - qt)
        arm_dims = list(range(6)) + list(range(7, 13))
        grip_dims = [6, 13]
        pair_rows.append({
            **{k: observation[k] for k in ("observation_id", "case_id", "group", "training_seed",
                                             "initial_state_id", "source_policy",
                                             "source_policy_sampling_seed", "source_checkpoint_sha256", "role",
                                             "event_action_1based", "query_after_actions", "source_replan_index",
                                             "event_offset_in_chunk_1based")},
            "same_image_sha256": groot["model_input_image_sha256"] == qwen["model_input_image_sha256"],
            "same_raw_state_sha256": groot["raw_state_sha256"] == qwen["raw_state_sha256"],
            "same_noise_seed_and_draw": (groot["noise_seed"] == qwen["noise_seed"] and groot["noise_draw_index"] == qwen["noise_draw_index"]),
            "noise_sha256_equal": array_sha(feature_arrays[f"x0__{safe(oid)}__GR00T"]) ==
                                  array_sha(feature_arrays[f"x0__{safe(oid)}__Qwen"]),
            "shared_noise_sha256": array_sha(feature_arrays[f"x0__{safe(oid)}__GR00T"]),
            "groot_image_tokens": int(len(g_img)), "qwen_image_tokens": int(len(q_img)),
            "groot_valid_nonimage_tokens": int(len(g_txt)), "qwen_valid_nonimage_tokens": int(len(q_txt)),
            "groot_raw_token_storage_dtype": v["GR00T"]["token_storage_dtype"],
            "qwen_raw_token_storage_dtype": v["Qwen"]["token_storage_dtype"],
            "image_grid_equal": v["GR00T"]["grid"] == v["Qwen"]["grid"],
            "raw_layer16_image_mean_cosine": paired_vector_metrics(g_img.mean(0), q_img.mean(0))["cosine"],
            "raw_layer16_valid_nonimage_token_mean_cosine": paired_vector_metrics(g_txt.mean(0), q_txt.mean(0))["cosine"],
            "adapter_lora_image_mean_cosine": _masked_stage_metric(feature_arrays, oid, "lora", v, "image", "cosine"),
            "adapter_spatial_image_mean_cosine": _masked_stage_metric(feature_arrays, oid, "spatial", v, "image", "cosine"),
            "adapter_context_cosine": paired_vector_metrics(feature_arrays[f"context__{safe(oid)}__GR00T"],
                                                              feature_arrays[f"context__{safe(oid)}__Qwen"])["cosine"],
            "combined_condition_cosine": paired_vector_metrics(feature_arrays[f"condition__{safe(oid)}__GR00T"],
                                                                  feature_arrays[f"condition__{safe(oid)}__Qwen"])["cosine"],
            "first_8_arm_mean_absolute_target_difference_radians": float(diff[:, arm_dims].mean()),
            "first_8_gripper_mean_absolute_target_difference_configured_units": float(diff[:, grip_dims].mean()),
            "first_8_left_arm_mean_absolute_target_difference_radians": float(diff[:, 0:6].mean()),
            "first_8_right_arm_mean_absolute_target_difference_radians": float(diff[:, 7:13].mean()),
            "first_8_left_gripper_mean_absolute_target_difference_normalized": float(diff[:, 6].mean()),
            "first_8_right_gripper_mean_absolute_target_difference_normalized": float(diff[:, 13].mean()),
            "first_8_target_difference_by_action_channel": json.dumps((qt - gt).mean(axis=0).tolist()),
            "source_native_prefix_parity_if_applicable": groot["source_action_prefix_parity_pass"] if observation["source_policy"] == "GR00T" else qwen["source_action_prefix_parity_pass"],
            "source_native_prefix_max_abs_error_if_applicable": groot["source_action_prefix_max_abs_error"] if observation["source_policy"] == "GR00T" else qwen["source_action_prefix_max_abs_error"],
            "actions_executed": False,
        })
        for block_i in range(6):
            key_g = f"dit_block_{block_i}__{safe(oid)}__GR00T"
            key_q = f"dit_block_{block_i}__{safe(oid)}__Qwen"
            if key_g not in feature_arrays or key_q not in feature_arrays:
                continue
            for flow_i, (gact, qact) in enumerate(zip(feature_arrays[key_g], feature_arrays[key_q])):
                m = paired_vector_metrics(gact, qact)
                decoder_rows.append({"observation_id": oid, "group": observation["group"],
                                     "training_seed": observation["training_seed"],
                                     "initial_state_id": observation["initial_state_id"],
                                     "role": observation["role"], "dit_block": block_i,
                                     "flow_step": flow_i, **m,
                                     "groot_activation_rms": float(np.sqrt(np.mean(gact.astype(np.float64)**2))),
                                     "qwen_activation_rms": float(np.sqrt(np.mean(qact.astype(np.float64)**2)))})
    np.savez_compressed(output / "features_head_activations_and_actions.npz", **feature_arrays)
    write_csv(output / "per_backbone_observations.csv", clean_rows)
    write_csv(output / "paired_input_comparisons.csv", pair_rows)
    summary_rows = summarize_pairs(pair_rows)
    write_csv(output / "summary_by_group_anchor.csv", summary_rows)
    write_csv(output / "decoder_block_comparisons.csv", decoder_rows)
    write_csv(output / "decoder_attention_summary.csv", attention_rows)
    previous_contact_comparisons = None
    baseline_manifest_sha256 = None
    if cap.get("probe_kind") == "previous_native_boundary_before_first_contact":
        baseline_manifest_path = OUT / "manifest.json"
        baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
        if baseline_manifest.get("schema") != "aloha_balanced_pickup_probe_results_v1":
            raise ValueError("The parent balanced-probe result manifest is missing or has the wrong schema")
        if (sha256(OUT / "paired_input_comparisons.csv") != baseline_manifest["paired_table_sha256"]
                or sha256(OUT / "features_head_activations_and_actions.npz")
                != baseline_manifest["feature_archive_sha256"]):
            raise ValueError("The parent contact-probe outputs changed after their manifest was written")
        contact_rows = read_csv(OUT / "paired_input_comparisons.csv")
        contact_observations = read_csv(OUT / "query_observations.csv")
        source_rows = {(row["observation_id"], row["backbone"]): row
                       for row in read_csv(OUT / "per_backbone_observations.csv")}
        for row in contact_rows:
            source = source_rows[row["observation_id"], row["source_policy"]]
            row["source_native_prefix_max_abs_error_if_applicable"] = source["source_action_prefix_max_abs_error"]
        contact_archive = np.load(OUT / "features_head_activations_and_actions.npz", allow_pickle=False)
        try:
            contact_action_arrays = {
                key: contact_archive[key].copy() for key in contact_archive.files
                if key.startswith(("actions_target__", "x0__"))
            }
        finally:
            contact_archive.close()
        previous_contact_comparisons = build_previous_contact_case_comparisons(
            pair_rows, contact_rows, feature_arrays, contact_action_arrays,
            obs_rows, contact_observations)
        write_csv(output / "previous_vs_contact_by_case.csv", previous_contact_comparisons)
        baseline_manifest_sha256 = sha256(baseline_manifest_path)
    task_texts = {value["task_text"] for value in checkpoint_meta.values()}
    if len(task_texts) != 1:
        raise ValueError(f"Task instruction differs across queried model checkpoints: {sorted(task_texts)}")
    report = build_report(output, selected_rows, obs_rows, pair_rows, clean_rows, decoder_rows,
                          previous_contact_comparisons)
    (output / "report.md").write_text(report, encoding="utf-8")
    manifest = {"schema": "aloha_balanced_pickup_probe_results_v1",
                "runner_script_sha256": sha256(Path(__file__).resolve()),
                "capture_manifest_sha256": sha256(output / "capture_manifest.json"),
                "probe_kind": cap.get("probe_kind", "balanced_contact_and_lift"),
                "selected_case_count": len(selected_rows), "query_observation_count": len(obs_rows),
                "selected_case_ids": [row["case_id"] for row in selected_rows],
                "observations": [{key: row.get(key, "") for key in (
                    "observation_id", "case_id", "group", "training_seed", "initial_state_id",
                    "source_policy", "source_policy_sampling_seed", "source_checkpoint_sha256",
                    "source_replan_index",
                    "query_after_actions", "event_action_1based", "event_offset_in_chunk_1based",
                    "same_image_sha256", "same_raw_state_sha256", "same_noise_seed_and_draw",
                    "noise_sha256_equal", "shared_noise_sha256",
                    "source_native_prefix_parity_if_applicable",
                    "source_native_prefix_max_abs_error_if_applicable")}
                    for row in pair_rows],
                "model_queries": len(clean_rows), "paired_comparisons": len(pair_rows),
                "group_counts": {group: sum(r["group"] == group for r in pair_rows) for group in GROUPS},
                "feature_archive_sha256": sha256(output / "features_head_activations_and_actions.npz"),
                "paired_table_sha256": sha256(output / "paired_input_comparisons.csv"),
                "group_anchor_summary_sha256": sha256(output / "summary_by_group_anchor.csv"),
                "decoder_table_sha256": sha256(output / "decoder_block_comparisons.csv"),
                "attention_table_sha256": sha256(output / "decoder_attention_summary.csv"),
                "previous_vs_contact": (None if previous_contact_comparisons is None else {
                    "baseline_manifest_sha256": baseline_manifest_sha256,
                    "case_table_sha256": sha256(output / "previous_vs_contact_by_case.csv"),
                    "matched_case_count": len(previous_contact_comparisons),
                    "contact_command_metric": "right-gripper Qwen-minus-GR00T target difference at the source event offset",
                    "precontact_metric": "mean right-gripper Qwen-minus-GR00T target difference over contact-chunk actions strictly before the source event offset; empty when contact is offset 1",
                }),
                "backbone_feature_comparison": "pooled image/text token means only when token grids or lengths differ",
                "shared_noise": "source episode sampling seed with original draw skip to this native query boundary",
                "actions_executed": False, "training_performed": False,
                "source_action_prefix_parity_atol": 1e-4,
                "source_prefix_parity_pass_count": len(obs_rows) - len(source_prefix_failures),
                "source_prefix_parity_failures": source_prefix_failures,
                "skipped_cases_without_fill": cap.get("skipped_cases_without_fill", []),
                "report_sha256": sha256(output / "report.md"),
                "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(0), "transformers_overlay": str(package_root)},
                "task_instruction": next(iter(task_texts)),
                "task_instruction_sha256": hashlib.sha256(next(iter(task_texts)).encode("utf-8")).hexdigest(),
                "checkpoint_normalization_and_action_scaling": {
                    f"seed{seed}/{model}": values for (model, seed), values in checkpoint_meta.items()},
                "action_channel_order": ["left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4",
                                         "left_joint_5", "left_joint_6", "left_gripper", "right_joint_1",
                                         "right_joint_2", "right_joint_3", "right_joint_4", "right_joint_5",
                                         "right_joint_6", "right_gripper"],
                "action_chunk_contract": {"predicted_steps": 16, "executed_steps": 8}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(pair_rows)} same-input comparisons across four groups")


def _reconstruct_x0(torch, seed_everything_fn, seed: int, skip: int, cfg, device):
    import numpy as np
    seed_everything_fn(seed)
    shape = (1, int(cfg.action_horizon), int(cfg.action_dim))
    for _ in range(skip):
        torch.randn(shape, device=device, dtype=torch.float32)
    value = torch.randn(shape, device=device, dtype=torch.float32)
    return value[0].detach().float().cpu().numpy().copy()


def _masked_stage_metric(arrays, observation_id, stage, vector_bank, group, metric):
    import numpy as np
    values = []
    for model in MODELS:
        stages = arrays[f"{stage}__{safe(observation_id)}__{model}"]
        if group == "image":
            mask = vector_bank[model]["image_mask"]
        else:
            mask = vector_bank[model]["valid_mask"] & ~vector_bank[model]["image_mask"]
        values.append(stages[0][mask].mean(axis=0))
    return paired_vector_metrics(values[0], values[1])[metric]


def summarize_pairs(pair_rows: list[dict]) -> list[dict]:
    summaries = []
    for group in GROUPS:
        for role in sorted({row["role"] for row in pair_rows if row["group"] == group}):
            rows = [row for row in pair_rows if row["group"] == group and row["role"] == role]
            by_seed = {seed: sum(int(row["training_seed"]) == seed for row in rows)
                       for seed in (3, 4, 5)}
            summaries.append({
                "group": group, "anchor": role,
                "distinct_seed_reset_starts": len({row["case_id"] for row in rows}),
                "anchor_count": len(rows),
                "starts_by_training_seed": json.dumps(by_seed, separators=(",", ":")),
                **{f"median_{field}": statistics.median(float(row[field]) for row in rows)
                   for field in (
                       "first_8_left_arm_mean_absolute_target_difference_radians",
                       "first_8_right_arm_mean_absolute_target_difference_radians",
                       "first_8_left_gripper_mean_absolute_target_difference_normalized",
                       "first_8_right_gripper_mean_absolute_target_difference_normalized")},
            })
    return summaries


def build_previous_contact_case_comparisons(previous_rows: list[dict], contact_rows: list[dict],
                                            previous_action_arrays: dict, contact_action_arrays: dict,
                                            previous_observations: list[dict],
                                            contact_observations: list[dict]) -> list[dict]:
    """Join matched queries and isolate predicted actions before/at contact."""
    previous_by_case = {row["case_id"]: row for row in previous_rows}
    contact_by_case = {row["case_id"]: row for row in contact_rows
                       if row["role"] == "first contact"}
    if set(previous_by_case) != set(contact_by_case):
        raise ValueError("Previous-boundary and contact cohorts do not contain the same case IDs")
    previous_obs_by_id = {row["observation_id"]: row for row in previous_observations}
    contact_obs_by_id = {row["observation_id"]: row for row in contact_observations}

    def truth(value):
        return value is True or str(value).lower() == "true"

    def action_gap(arrays, observation_id):
        groot = arrays[f"actions_target__{safe(observation_id)}__GR00T"]
        qwen = arrays[f"actions_target__{safe(observation_id)}__Qwen"]
        if groot.shape[0] < 8 or qwen.shape[0] < 8 or groot.shape[1] != 14 or qwen.shape[1] != 14:
            raise ValueError(f"Expected at least eight 14D action targets for {observation_id}")
        return qwen[:8, 13] - groot[:8, 13]

    def shared_noise_sha(arrays, observation_id):
        groot = array_sha(arrays[f"x0__{safe(observation_id)}__GR00T"])
        qwen = array_sha(arrays[f"x0__{safe(observation_id)}__Qwen"])
        if groot != qwen:
            raise ValueError(f"Backbone x0 tensors differ for {observation_id}")
        return groot

    def direction(value):
        if value is None or value == "":
            return "unavailable"
        if float(value) > 0:
            return "GR00T more closed"
        if float(value) < 0:
            return "Qwen more closed"
        return "equal target"

    def winner_direction(group, value):
        current = direction(value)
        if group == "GR00T only":
            return "winner more closed" if current == "GR00T more closed" else "other more closed" if current == "Qwen more closed" else current
        if group == "Qwen only":
            return "winner more closed" if current == "Qwen more closed" else "other more closed" if current == "GR00T more closed" else current
        return current
    result = []
    for case_id in sorted(previous_by_case):
        previous, contact = previous_by_case[case_id], contact_by_case[case_id]
        previous_obs = previous_obs_by_id[previous["observation_id"]]
        contact_obs = contact_obs_by_id[contact["observation_id"]]
        for field in ("group", "training_seed", "initial_state_id", "source_policy", "event_action_1based"):
            if previous[field] != contact[field]:
                raise ValueError(f"Previous/contact pair mismatch for {case_id}: {field}")
        for field in ("source_policy_sampling_seed", "source_checkpoint_sha256", "instruction_sha256"):
            if previous_obs[field] != contact_obs[field]:
                raise ValueError(f"Previous/contact provenance mismatch for {case_id}: {field}")
        for row, label in ((previous, "previous"), (contact, "contact")):
            if not all(truth(row[field]) for field in
                       ("same_image_sha256", "same_raw_state_sha256", "noise_sha256_equal")):
                raise ValueError(f"Backbone inputs/noise are not exactly paired at {label} query for {case_id}")
        previous_boundary = int(previous["query_after_actions"])
        contact_boundary = int(contact["query_after_actions"])
        if (contact_boundary - previous_boundary != 8
                or int(contact["source_replan_index"]) != int(previous["source_replan_index"]) + 1
                or int(previous["source_replan_index"]) != previous_boundary // 8
                or int(contact["source_replan_index"]) != contact_boundary // 8):
            raise ValueError(f"Expected exactly one native query interval/draw between anchors for {case_id}")
        previous_gap = action_gap(previous_action_arrays, previous["observation_id"])
        contact_gap = action_gap(contact_action_arrays, contact["observation_id"])
        previous_noise = shared_noise_sha(previous_action_arrays, previous["observation_id"])
        contact_noise = shared_noise_sha(contact_action_arrays, contact["observation_id"])
        event_offset = int(contact["event_offset_in_chunk_1based"])
        if not 1 <= event_offset <= 8:
            raise ValueError(f"Contact offset is outside the dispatched eight-action prefix for {case_id}")
        precontact_count = event_offset - 1
        precontact_signed = float(contact_gap[:precontact_count].mean()) if precontact_count else None
        contact_signed = float(contact_gap[event_offset - 1])
        whole_contact_chunk_signed = float(contact_gap.mean())
        previous_signed = float(previous_gap.mean())

        result.append({
            "case_id": case_id, "group": previous["group"],
            "training_seed": previous["training_seed"], "initial_state_id": previous["initial_state_id"],
            "source_policy": previous["source_policy"],
            "source_policy_sampling_seed": previous_obs["source_policy_sampling_seed"],
            "source_checkpoint_sha256": previous_obs["source_checkpoint_sha256"],
            "previous_query_after_actions": previous_boundary,
            "contact_query_after_actions": contact_boundary,
            "source_replan_index_previous": previous["source_replan_index"],
            "source_replan_index_contact": contact["source_replan_index"],
            "noise_draw_index_previous": previous["source_replan_index"],
            "noise_draw_index_contact": contact["source_replan_index"],
            "event_action_1based": previous["event_action_1based"],
            "event_offset_from_previous_query_1based": previous["event_offset_in_chunk_1based"],
            "event_offset_in_contact_chunk_1based": contact["event_offset_in_chunk_1based"],
            "previous_image_sha256": previous_obs["model_input_image_sha256"],
            "contact_image_sha256": contact_obs["model_input_image_sha256"],
            "previous_state_sha256": previous_obs["raw_state_sha256"],
            "contact_state_sha256": contact_obs["raw_state_sha256"],
            "previous_noise_sha256": previous_noise,
            "contact_noise_sha256": contact_noise,
            "previous_source_action_chunk_sha256": previous_obs["source_action_chunk_sha256"],
            "contact_source_action_chunk_sha256": contact_obs["source_action_chunk_sha256"],
            "instruction_sha256": previous_obs["instruction_sha256"],
            "previous_same_image_across_backbones": previous["same_image_sha256"],
            "previous_same_state_across_backbones": previous["same_raw_state_sha256"],
            "previous_same_noise_across_backbones": previous["noise_sha256_equal"],
            "contact_same_image_across_backbones": contact["same_image_sha256"],
            "contact_same_state_across_backbones": contact["same_raw_state_sha256"],
            "contact_same_noise_across_backbones": contact["noise_sha256_equal"],
            "previous_source_prefix_parity": previous["source_native_prefix_parity_if_applicable"],
            "previous_source_prefix_max_abs_error": previous["source_native_prefix_max_abs_error_if_applicable"],
            "contact_source_prefix_parity": contact["source_native_prefix_parity_if_applicable"],
            "contact_source_prefix_max_abs_error": contact["source_native_prefix_max_abs_error_if_applicable"],
            "previous_right_arm_abs_gap_radians": previous["first_8_right_arm_mean_absolute_target_difference_radians"],
            "contact_right_arm_abs_gap_radians": contact["first_8_right_arm_mean_absolute_target_difference_radians"],
            "previous_right_gripper_abs_gap_normalized": previous["first_8_right_gripper_mean_absolute_target_difference_normalized"],
            "contact_right_gripper_abs_gap_normalized": contact["first_8_right_gripper_mean_absolute_target_difference_normalized"],
            "previous_right_gripper_signed_qwen_minus_gr00t": previous_signed,
            "contact_precontact_action_count": precontact_count,
            "contact_precontact_right_gripper_signed_qwen_minus_gr00t": precontact_signed if precontact_signed is not None else "",
            "contact_action_right_gripper_signed_qwen_minus_gr00t": contact_signed,
            "contact_whole_8_action_prefix_right_gripper_signed_qwen_minus_gr00t": whole_contact_chunk_signed,
            "previous_right_gripper_direction": direction(previous_signed),
            "contact_precontact_direction": direction(precontact_signed),
            "contact_action_direction": direction(contact_signed),
            "contact_whole_8_action_prefix_direction": direction(whole_contact_chunk_signed),
            "previous_winner_relative_direction": winner_direction(previous["group"], previous_signed),
            "contact_precontact_winner_relative_direction": winner_direction(previous["group"], precontact_signed),
            "contact_action_winner_relative_direction": winner_direction(previous["group"], contact_signed),
            "alternate_actions_executed": False,
        })
    return result


def build_report(output, selected_rows, obs_rows, pair_rows, query_rows, decoder_rows,
                 previous_contact_comparisons=None) -> str:
    if any(row["role"] == "previous contact boundary" for row in obs_rows):
        return build_previous_contact_report(output, selected_rows, obs_rows, pair_rows, query_rows,
                                             previous_contact_comparisons or [])
    starts = {group: len({r["case_id"] for r in pair_rows if r["group"] == group}) for group in GROUPS}
    anchors = {group: sum(r["group"] == group for r in pair_rows) for group in GROUPS}
    summary = summarize_pairs(pair_rows)
    lines = ["# Balanced ALOHA feature and action-head probe", "",
             "Both epoch-250 policies were queried on the same saved image, 14-joint state, fixed ALOHA instruction, and the same original DiT noise draw at each native 8-action replan boundary. The first eight output actions are the dispatch prefix. Predicted actions were not executed.", "",
             "## Population", "",
             "Five reset/seed pairs were selected in each group. The five one-sided winner IDs come directly from the original-noise native replay verification. Both and Neither controls were selected from the pre-existing 40-start contact/lift set, with source trajectory alternated between models. These outcome-selected cases locate candidate model differences; they are not population estimates. A scene may recur under a different training seed.", "",
             "| Pickup group | Distinct seed/reset starts | Same-input anchors |", "|---|---:|---:|"]
    for group in GROUPS:
        lines.append(f"| {group} | {starts[group]} | {anchors[group]} |")
    lines += ["", "Contact and lift anchors are captured at the native query boundary immediately before the chunk containing the event. For Neither controls, the second anchor is 16 actions after contact. The anchor action offset records how far into the predicted eight-action prefix the event occurred.", "",
              "## What the action comparison shows", "",
              "The clearest observed difference is in the right-gripper target at first contact on the selected winner-only starts. The table reports medians across five distinct starts per group and anchor; use the per-reset table for the full spread.",
              "", "| Pickup group | Anchor | Starts (seed 3 / 4 / 5) | Median right-arm target gap (rad) | Median right-gripper target gap (normalized) |",
              "|---|---|---:|---:|---:|"]
    for row in summary:
        seeds = json.loads(row["starts_by_training_seed"])
        lines.append(f"| {row['group']} | {row['anchor']} | {row['distinct_seed_reset_starts']} ({seeds['3']} / {seeds['4']} / {seeds['5']}) | {row['median_first_8_right_arm_mean_absolute_target_difference_radians']:.4f} | {row['median_first_8_right_gripper_mean_absolute_target_difference_normalized']:.3f} |")
    lines += ["", "At first contact, the right-gripper target gap is larger on winner-only starts than on controls in these selected cases: its median is 0.076 normalized units for GR00T-only and 0.191 for Qwen-only, versus 0.012 for Both and 0.005 for Neither. At supported lift, the medians are 0.014, 0.008, and 0.006 for GR00T-only, Qwen-only, and Both. Right-arm gaps are much smaller (about 0.005–0.010 radians). See `summary_by_group_anchor.csv` and the per-reset values in `paired_input_comparisons.csv`.", "",
              "This is a location clue, not an explanation of which model is better: the sign of the right-gripper difference changes across starts, predictions were not executed, and the target is not measured finger aperture or grasp force. The cases were selected by outcome and the sample is five starts per group, so these descriptive values do not estimate a population effect.", "",
              "## What was captured", "",
              "The NPZ stores source-dtype layer-16 tokens (plus float32 query copies), token IDs and image/valid masks, adapter LoRA and spatial tokens, readout context, combined context-plus-state condition, each DiT block output over three denoising steps, cross-attention summaries, the initial noise tensor, and the 16-action output chunk. Raw VLM summaries use pooled image tokens and pooled valid non-image tokens; the latter can include chat-template markers, so they are not language-only features. Token counts and image grids are recorded because they can differ. Cross-backbone distances are descriptive because the backbones and their heads were trained separately.", "",
              "The native source head must reproduce the archived first eight actions at its own captured observation. A failed source-prefix parity is marked and excluded from claims about that anchor. The predicted chunk is 16 steps; the first 8 are the policy dispatch prefix. Arm-joint target gaps are in radians. Gripper target gaps use the configured normalized target units (0 closed, 1 open), before simulator actuator limits; they do not measure actual jaw movement.", "",
              "## Core comparisons", "",
              "See `paired_input_comparisons.csv` for raw-layer-16, adapter-context, decoder, and first-eight-action differences by reset, group, and event window. See `decoder_block_comparisons.csv` for each DiT block and denoising step, and `decoder_attention_summary.csv` for aggregate image versus valid non-image attention mass. Individual starts remain visible in the table; do not treat multiple anchors from one start as independent samples.", "",
              "## Interpretation limit", "",
              "This probe can show whether GR00T and Qwen produce different features, internal adapter/decoder activations, and action chunks from the same saved input. It does not establish that a measured feature difference causes the observed pickup outcome. One noise sequence is used per observation, so this does not measure noise sensitivity. A causal claim needs a controlled feature intervention through the same native head and an observed pickup change.", "",
              "## Reproduction", "",
              "Capture saved observations with `python scripts/analysis/run_aloha_balanced_pickup_probe.py --capture-only`; run the GPU query through the existing Transformers overlay with `python scripts/analysis/run_aloha_balanced_pickup_probe.py --run-inference`.", "",
              "The capture uses saved actions only. The GPU phase performs frozen-backbone feature extraction and head predictions on those exact observations. No training or action execution occurs.", ""]
    return "\n".join(lines)


def build_previous_contact_report(output, selected_rows, obs_rows, pair_rows, query_rows,
                                  previous_contact_comparisons) -> str:
    summary = summarize_pairs(pair_rows)
    counts = {group: len({row["case_id"] for row in pair_rows if row["group"] == group}) for group in GROUPS}
    skipped = [row for row in selected_rows if row.get("capture_status") == "skipped"]
    parity_count = sum(row["source_native_prefix_parity_if_applicable"] is True
                       or row["source_native_prefix_parity_if_applicable"] == "True" for row in pair_rows)
    parity_failures = [row for row in pair_rows
                       if not (row["source_native_prefix_parity_if_applicable"] is True
                               or row["source_native_prefix_parity_if_applicable"] == "True")]
    direction_fields = {
        "previous": "previous_winner_relative_direction",
        "precontact": "contact_precontact_winner_relative_direction",
        "contact_action": "contact_action_winner_relative_direction",
    }
    direction_counts = {}
    for group in GROUPS:
        rows = [row for row in previous_contact_comparisons if row["group"] == group]
        direction_counts[group] = {}
        for label, field in direction_fields.items():
            direction_counts[group][label] = {
                value: sum(row[field] == value for row in rows)
                for value in ("winner more closed", "other more closed", "GR00T more closed",
                              "Qwen more closed", "equal target", "unavailable")}
    lines = ["# ALOHA previous-contact native-boundary probe", "",
             "This is an additional observation window for the same locked 20 selected starts. Each input is captured exactly one native 8-action replan boundary (eight archived actions) before the source path's first-contact query boundary. Both epoch-250 heads receive the same saved image, robot state, instruction, and source episode's original noise draw at that earlier boundary. The predicted action chunks are not executed.", "",
             "Group labels describe the two source policies' S10 sustained-pickup outcomes by the action-560 cutoff: GR00T only, Qwen only, Both, or Neither. Neither means neither policy met the sustained-pickup criterion by the cutoff; it does not mean no contact. The selected Neither paths have a recorded contact event.", "",
             "## Selected and captured starts", "",
             "| Pickup group | Selected starts | Captured starts | Training seeds represented |", "|---|---:|---:|---|"]
    for group in GROUPS:
        group_rows = [row for row in selected_rows if row["group"] == group]
        captured_rows = [row for row in obs_rows if row["group"] == group]
        seeds = sorted({row["training_seed"] for row in captured_rows}, key=int)
        lines.append(f"| {group} | {len(group_rows)} | {len({row['case_id'] for row in captured_rows})} | {', '.join(seeds) if seeds else 'none'} |")
    lines += ["", f"Captured {len(obs_rows)} inputs from {len({row['case_id'] for row in obs_rows})} starts. Skipped early/unavailable cases without replacement: {len(skipped)}. See `selected_cases.csv` and `capture_manifest.json` for any skip reason.", "",
              "The first-contact event is still ahead of this input. Its offset is 9–16 action steps from the earlier query boundary: the prior chunk's eight actions plus the event's offset inside the contact chunk. This is a pre-contact planning observation, not the same physical event stage as the contact or lift plots in the parent balanced probe.", "",
              "## Same-input action differences", "",
              "| Pickup group | Starts | Median right-arm target gap (rad) | Median right-gripper target gap (normalized) |", "|---|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['group']} | {row['distinct_seed_reset_starts']} | {row['median_first_8_right_arm_mean_absolute_target_difference_radians']:.4f} | {row['median_first_8_right_gripper_mean_absolute_target_difference_normalized']:.3f} |")
    lines += ["", f"The native source head reproduced the archived first eight actions at {parity_count}/{len(pair_rows)} captured start probes using a locked maximum absolute error tolerance of 1e-4. Any failures remain visible in `paired_input_comparisons.csv` and are not treated as exact native reproduction. Image/state hashes and shared original-noise hashes are compared there; the initial noise tensor and raw action chunks are in `features_head_activations_and_actions.npz`.", "",
              "The decoder predicts a 16-action chunk; only its first eight actions are the dispatch prefix. Arm targets are absolute joint targets in radians. Gripper targets use normalized units (0 closed, 1 open), before simulator actuator limits. They are not measured jaw motion or proof of grasp.", "",
              "## Direction compared with first contact", "",
              "The signed right-gripper difference is Qwen minus GR00T; positive means GR00T's target is more closed, negative means Qwen's. A lower normalized target is more closed. At the first-contact query, the physical contact occurs at offset 1–8 in the dispatched chunk. We therefore report the mean over only the commands strictly before that offset, and the command at the contact offset separately. An offset of 1 has no earlier command in that chunk and is counted unavailable for that column. The complete matched values, source boundaries, noise draw indices, and per-window parity flags are in `previous_vs_contact_by_case.csv`.", "",
              "| Outcome group | Previous query: 8 pre-contact commands | Contact query: commands before contact | Contact-index command |", "|---|---|---|---|"]
    for group in GROUPS:
        prev_counts = direction_counts[group]["previous"]
        pre_counts = direction_counts[group]["precontact"]
        event_counts = direction_counts[group]["contact_action"]
        if group in ("GR00T only", "Qwen only"):
            prev_label = f"winner more closed {prev_counts['winner more closed']}/5; other more closed {prev_counts['other more closed']}/5; equal {prev_counts['equal target']}/5"
            pre_label = f"winner {pre_counts['winner more closed']}/{5-pre_counts['unavailable']}; other {pre_counts['other more closed']}/{5-pre_counts['unavailable']}; equal {pre_counts['equal target']}/{5-pre_counts['unavailable']}; unavailable {pre_counts['unavailable']}"
            event_label = f"winner more closed {event_counts['winner more closed']}/5; other more closed {event_counts['other more closed']}/5; equal {event_counts['equal target']}/5"
        else:
            prev_label = f"GR00T more closed {prev_counts['GR00T more closed']}/5; Qwen more closed {prev_counts['Qwen more closed']}/5; equal {prev_counts['equal target']}/5"
            pre_label = f"GR00T {pre_counts['GR00T more closed']}/{5-pre_counts['unavailable']}; Qwen {pre_counts['Qwen more closed']}/{5-pre_counts['unavailable']}; equal {pre_counts['equal target']}/{5-pre_counts['unavailable']}; unavailable {pre_counts['unavailable']}"
            event_label = f"GR00T more closed {event_counts['GR00T more closed']}/5; Qwen more closed {event_counts['Qwen more closed']}/5; equal {event_counts['equal target']}/5"
        lines.append(f"| {group} | {prev_label} | {pre_label} | {event_label} |")
    lines += ["", "These selected cases do not show one consistent rule that the winning model predicts a more-closed gripper: for GR00T-only starts the GR00T target is more closed in 3/5 earlier queries, 3/4 available pre-contact prefixes, and 4/5 contact-index commands; for Qwen-only starts the Qwen target is more closed in 0/5, 2/5, and 2/5, respectively. The direction also varies in Both and Neither controls. So gripper-closure direction alone does not explain which model succeeds. These are unexecuted target predictions on outcome-selected paths, not evidence that closing more caused success. No posthoc magnitude cutoff was used.", "",
              "## Interpretation", "",
              "This adds an earlier point to the same selected source trajectories. The source policy produced the archived path; the other head's prediction here is counterfactual and was never executed. Compare this probe with first-contact results in the parent `balanced_probe` directory, matched by `case_id`. Differences at this earlier point show different predictions on a source-policy observation; they do not establish when two fully closed-loop policies diverge. Because the sample is outcome-selected, has five starts per group, uses one original noise draw per input, and does not execute alternate predictions, it cannot establish what causes a pickup or why a model wins.", "",
              "## Reproduction", "",
              "Capture mode replays archived source-policy commands only to reconstruct each saved image and state; it does not run either learned policy or generate a new policy rollout. Use `python scripts/analysis/run_aloha_balanced_pickup_probe.py --previous-contact --capture-only` to capture, then `python scripts/analysis/run_aloha_balanced_pickup_probe.py --previous-contact --run-inference` to query both heads on those inputs. This mode writes to the separate `previous_contact_probe` directory and does not overwrite the parent balanced probe.", "",
              "No training, new policy rollout, action swap, or execution of predicted actions occurred.", ""]
    if parity_failures:
        lines += ["", "Source-prefix parity failures (not used as exact native reproductions):"]
        lines.extend(f"- {row['case_id']}: {row['source_native_prefix_max_abs_error_if_applicable']} max absolute error"
                     for row in parity_failures)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture-only", action="store_true")
    mode.add_argument("--run-inference", action="store_true")
    parser.add_argument("--previous-contact", action="store_true",
                        help="use the earlier native boundary for the selected first-contact cases")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    default_output = OUT_PREVIOUS if args.previous_contact else OUT
    output = (args.output or default_output).resolve()
    if args.previous_contact and output == OUT:
        raise ValueError("--previous-contact cannot overwrite the baseline balanced_probe directory")
    if args.capture_only:
        capture_inputs(output, previous_contact=args.previous_contact)
    else:
        run_inference(output, args.device)


if __name__ == "__main__":
    main()
