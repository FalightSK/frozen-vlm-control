"""Replay matched LIBERO prompt pairs and score all available goals."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from run_libero_strong_paraphrases import (
    CAMERA, CAMERA_WRIST, DEFAULT_CANONICAL, ROOT, STUDY, LiberoAgent, _array_sha256,
    checkpoint_config, deterministic_inference, file_digest, get_config, load_init_states,
    load_policy, make_env, np, read_json, run_episode, seed_everything, torch,
)


RUN = ROOT / "asset/durable/analysis/libero_strong_paraphrases_v2"
OUTPUT = ROOT / "tmp/libero_paraphrase_behavior"
SEED, START = 3, 14
TASKS = (0, 1)
MODELS = {"exp05": "GR00T", "exp06": "Qwen"}


def replay(env, agent, cfg, archived, states, goals, video):
    actions, frames, first_goal_steps = [], [], {}
    initial_views = []

    def capture(step, wrapped, obs, action, _done):
        domain = wrapped.env
        if step == 0:
            initial_views.extend(_array_sha256(np.asarray(obs[camera])) for camera in (CAMERA, CAMERA_WRIST))
        else:
            actions.append(np.asarray(action).tolist())
        for index, predicates in goals.items():
            if index not in first_goal_steps and all(domain._eval_predicate(p) for p in predicates):
                first_goal_steps[index] = step
        if step % 5 == 0 or _done:
            views = [np.asarray(obs[camera])[::-1] for camera in (CAMERA, CAMERA_WRIST)]
            frames.append(Image.fromarray(np.concatenate(views, axis=1).copy()))

    seed_everything(archived["sampling_seed"])
    outcome = run_episode(env, agent, cfg, archived["instruction"],
                          seed=archived["environment_seed"], init_state=states[archived["start"]],
                          frame_callback=capture)
    assert outcome["initial_state_sha256"] == archived["state_hash"]
    assert initial_views == archived["view_hashes"]
    assert (outcome["success"], outcome["steps"]) == (archived["success"], archived["steps"])
    requested = first_goal_steps.get(archived["task"])
    assert (requested is not None) == outcome["success"] and requested != 0
    frames[0].save(video, save_all=True, append_images=frames[1:], duration=200, loop=0)
    return {
        "instruction": archived["instruction"], "success": outcome["success"], "steps": outcome["steps"],
        "first_goal_steps": first_goal_steps, "goals_already_true_at_reset": [i for i, s in first_goal_steps.items() if s == 0],
        "video": video.name, "actions": actions,
    }


def main():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--start", type=int, default=START)
    parser.add_argument("--tasks", type=int, nargs="+", default=TASKS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    deterministic_inference()
    args.output.mkdir(parents=True, exist_ok=True)
    with (RUN / "paired_comparisons.csv").open(newline="", encoding="utf-8-sig") as stream:
        pairs = {(r["model"], int(r["task"]), int(r["seed"]), int(r["start"])): r
                 for r in csv.DictReader(stream)}
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks = [suite.get_task(index) for index in range(10)]
    bddl = [Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file for task in tasks]
    goals = {index: robosuite_parse_problem(str(path))["goal_state"] for index, path in enumerate(bddl)}
    results = []
    for exp, model in MODELS.items():
        checkpoint = ROOT / f"asset/durable/libero/evaluation_checkpoints/{STUDY}/{exp}/seed_{args.seed:03}/final_test.pt"
        checkpoint_hash = file_digest(checkpoint)
        metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = checkpoint_config(get_config("libero", exp), metadata, "libero", verify_live_encoder=True)
        del metadata
        vlm, head = load_policy(cfg, checkpoint, "cuda")
        agent = LiberoAgent(vlm, head, cfg, "cuda")
        for task in args.tasks:
            pair = pairs[model, task, args.seed, args.start]
            stem = f"{exp}_s{args.seed}_t{task}_r{args.start}"
            canonical = read_json(DEFAULT_CANONICAL / f"{stem}_canonical.json")
            rewritten = read_json(RUN / f"{stem}_paraphrase.json")
            for prefix, record in (("canonical", canonical), ("paraphrase", rewritten)):
                assert record["instruction"] == pair[f"{prefix}_prompt"]
                assert str(record["success"]) == pair[f"{prefix}_success"]
            for field in ("checkpoint_sha256", "sampling_seed", "environment_seed", "state_hash", "view_hashes"):
                assert canonical[field] == rewritten[field], field
            assert canonical["checkpoint_sha256"] == checkpoint_hash
            states = load_init_states(tasks[task])
            env = make_env(str(bddl[task]), cfg)
            try:
                # Both tasks share the tabletop domain. Check every predicate
                # can be resolved here before making alternate-goal claims.
                for predicates in goals.values():
                    for predicate in predicates:
                        env.env._eval_predicate(predicate)
                original = replay(env, agent, cfg, canonical, states, goals, args.output / f"{stem}_canonical.gif")
                revised = replay(env, agent, cfg, rewritten, states, goals, args.output / f"{stem}_paraphrase.gif")
            finally:
                env.close()
            n = min(cfg.inference_horizon, len(original["actions"]), len(revised["actions"]))
            delta = np.asarray(revised["actions"][:n]) - np.asarray(original["actions"][:n])
            results.append({"model": model, "task": task, "seed": args.seed, "start": args.start,
                            "first_chunk_steps": n, "first_action_delta": delta[0].tolist(),
                            "first_chunk_mae_by_channel": np.abs(delta).mean(axis=0).tolist(),
                            "canonical": original, "paraphrase": revised})
            (args.output / "results.json").write_text(json.dumps({"goals": goals, "pairs": results}, indent=2))
            print(model, task, "canonical goal steps", original["first_goal_steps"],
                  "paraphrase goal steps", revised["first_goal_steps"], flush=True)
        del agent, vlm, head
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
