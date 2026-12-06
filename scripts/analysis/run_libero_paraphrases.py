"""Evaluate existing LIBERO-Goal near paraphrases on matched held-out resets."""
import argparse
import csv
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
PARAPHRASES = runpy.run_path(str(ROOT / "data/libero/paraphrases.py"))["PARAPHRASES"]
from envs.libero_env import (CAMERA, CAMERA_WRIST, LiberoAgent, _array_sha256,
                             load_init_states, make_env, run_episode)
from experiment_protocol import checkpoint_config, file_digest, sampling_seed, seed_everything
from scripts.eval_libero import load_policy
from scripts.evaluate import deterministic_inference

STUDY = "libero_progression_120_v1/c6854e3ff020/libero"
STARTS = (14, 34)
SEEDS = (3, 4, 5)
MODELS = {"exp05": "GR00T", "exp06": "Qwen"}


def main():
    from libero.libero import benchmark, get_libero_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    deterministic_inference()
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks = [suite.get_task(i) for i in range(10)]
    canonical = {t.language for t in tasks}
    assert canonical == set(PARAPHRASES)
    prompts = {}
    for i, task in enumerate(tasks):
        # For the plate instruction, use the existing variant that retains a destination.
        index = int(task.language == "push the plate to the front of the stove")
        near = PARAPHRASES[task.language]["near"][index]
        assert near.casefold().strip() not in {s.casefold().strip() for s in canonical}
        prompts[i] = {"canonical": task.language, "near": near}
    manifest = dict(starts=STARTS, seeds=SEEDS, prompts=prompts, devices=["cuda"],
                    prompt_file_sha256=file_digest(ROOT/"data/libero/paraphrases.py"),
                    runner_sha256=file_digest(Path(__file__)))
    manifest_file = out/"design.json"
    manifest_json = json.dumps(manifest, indent=2)
    if manifest_file.exists():
        assert manifest_file.read_text() == manifest_json
    manifest_file.write_text(manifest_json)
    records = defaultdict(dict)
    for exp in MODELS:
        for seed in SEEDS:
            relative = f"{STUDY}/{exp}/seed_{seed:03}/final_test"
            checkpoint = ROOT/f"asset/durable/libero/evaluation_checkpoints/{relative}.pt"
            locked = json.loads((ROOT/f"asset/durable/libero/evaluation_results/{relative}.json").read_text())
            assert file_digest(checkpoint) == locked["checkpoint_sha256"]
            expected = {(r["task"], r["initial_state_id"]): r for r in locked["results"]}
            pending = []
            for t in range(10):
                for start in STARTS:
                    for label in prompts[t]:
                        path = out/f"{exp}_s{seed}_t{t}_r{start}_{label}.json"
                        if path.exists():
                            row = json.loads(path.read_text())
                            assert row["checkpoint_sha256"] == locked["checkpoint_sha256"]
                            records[exp, seed, t, start][label] = row
                        else:
                            pending.append((t,start,label,path))
            if not pending:
                continue
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            cfg = checkpoint_config(get_config("libero", exp), ck, "libero", verify_live_encoder=True)
            del ck
            assert cfg.n_views == 2 and cfg.sim_max_steps == 400
            vlm, head = load_policy(cfg, checkpoint, "cuda")
            agent = LiberoAgent(vlm, head, cfg, "cuda")
            for t, task in enumerate(tasks):
                block = [p for p in pending if p[0] == t]
                if not block:
                    continue
                states = load_init_states(task)
                bddl = Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file
                env = make_env(str(bddl), cfg)
                try:
                    for _, start, label, path in block:
                        ref = expected[t,start]
                        sample = sampling_seed("libero",seed,t,start)
                        assert sample == ref["policy_sampling_seed"]
                        assert _array_sha256(states[start]) == ref["libero_init_state_sha256"]
                        view_hashes = []

                        def capture(step, wrapped, obs, action, done):
                            if step == 0:
                                view_hashes.extend(_array_sha256(np.asarray(obs[k])) for k in (CAMERA,CAMERA_WRIST))

                        seed_everything(sample)
                        outcome = run_episode(env,agent,cfg,prompts[t][label],seed=ref["environment_seed"],
                                              init_state=states[start],frame_callback=capture)
                        assert outcome["initial_state_sha256"] == ref["initial_state_sha256"]
                        assert len(view_hashes) == 2 and view_hashes[0] == ref["initial_observation_sha256"]
                        row = dict(model=MODELS[exp], seed=seed, task=t, start=start, condition=label,
                                   instruction=prompts[t][label], success=outcome["success"], steps=outcome["steps"],
                                   archived_canonical_success=ref["success"], sampling_seed=sample,
                                   environment_seed=ref["environment_seed"], view_hashes=view_hashes,
                                   state_hash=outcome["initial_state_sha256"], checkpoint_sha256=locked["checkpoint_sha256"])
                        paired = records[exp,seed,t,start]
                        assert all(r["view_hashes"] == view_hashes for r in paired.values())
                        paired[label] = row
                        temp = path.with_suffix(".partial")
                        temp.write_text(json.dumps(row))
                        temp.replace(path)
                        print(f"{exp} seed={seed} task={t} start={start} {label} success={row['success']}",flush=True)
                finally:
                    env.close()
            del agent, head, vlm
            torch.cuda.empty_cache()
    assert len(records)==120
    summary=[]
    for (exp,seed,task,start), pair in sorted(records.items()):
        c,n = pair["canonical"],pair["near"]
        assert c["state_hash"] == n["state_hash"] and c["view_hashes"] == n["view_hashes"]
        assert c["sampling_seed"] == n["sampling_seed"]
        summary.append(dict(model=MODELS[exp],seed=seed,task=task,start=start,
                            canonical_success=c["success"],near_success=n["success"],
                            archived_canonical_success=c["archived_canonical_success"],
                            canonical_prompt=c["instruction"],near_prompt=n["instruction"]))
    with (out/"paired_results.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)
    print("Verified 240 rollouts in 120 matched pairs",flush=True)


if __name__=="__main__":
    main()
