# LIBERO-Goal paraphrase test

The closed-loop test uses one existing near paraphrase per goal from the repository's [held-out prompt bank](../../../data/libero/paraphrases.py). The first near variant is used except for plate pushing, which uses the second variant, “slide the plate to the stove's front.” Both plate variants retain the destination; the selected one changes the verb. The wording is checked against all ten canonical training strings. No new prompts are authored.

For every goal, use fixed held-out reset IDs 14 and 34. Each reset is reused for GR00T and Qwen at epoch 120, with training seeds 3, 4, and 5. Both prompt conditions are evaluated in the same runtime. This gives 120 matched head–reset pairs and 240 episodes. Checkpoint hashes, locked post-settle state and agent-view hashes, and the two fresh view hashes validate pairing. Both prompts use the same official goal, 400-step limit, and action sampling seed.

The test describes sensitivity to one mild rewording per familiar goal on a small reset subset. It does not estimate performance on arbitrary paraphrases.

The [runner](../../../scripts/analysis/run_libero_paraphrases.py) records each complete episode under `asset/durable/analysis/libero_paraphrases_v1/` and writes `paired_results.csv` after all 120 pairs verify. The [results and plots](results.md) include per-seed/task paired outcomes and canonical replay agreement. Recreate them with the [summarizer](../../../scripts/analysis/summarize_libero_paraphrases.py). Rerun the same command to resume a partial evaluation.

```powershell
python scripts/analysis/run_libero_paraphrases.py --output-dir asset/durable/analysis/libero_paraphrases_v1
python scripts/analysis/summarize_libero_paraphrases.py
```

Use the existing `vla_libero` environment.

## Additional rewording across all ten goals

The follow-up uses one [meaning-preserving rewrite per goal](strong_prompt_manifest.json). The prompts retain the named objects and the goal relations. The comparison uses all ten tasks equally, both backbones, training seeds 3–5, and the same reset IDs 14 and 34. Each new rollout is paired with its verified canonical rollout from the earlier run. The sampling seed is shared within a pair. The earlier run did not store the individual decoder noise tensors.

The primary outcome is the same official task success used in the benchmark. Compare how often rewording loses a canonical success or gains one after a canonical failure. The evaluation has two starts per task and one rewrite per task, and the same starts are repeated across the six trained policies.

See the [combined report and task plot](strong/report.md) for results from both wording sets and all three training seeds.

```powershell
python scripts/analysis/run_libero_strong_paraphrases.py --prompt-manifest evidence/libero/paraphrases/strong_prompt_manifest.json --output-dir tmp/libero_paraphrase_replay --preflight
python scripts/analysis/run_libero_strong_paraphrases.py --prompt-manifest evidence/libero/paraphrases/strong_prompt_manifest.json --output-dir tmp/libero_paraphrase_replay
python scripts/analysis/summarize_libero_strong_paraphrases.py --new tmp/libero_paraphrase_replay/paired_comparisons.csv --output tmp/libero_paraphrase_report
```

Running the summarizer without arguments reads the completed study's archived records. A fresh evaluation uses a separate output directory to preserve those records and their runner hashes.

## What changed in selected failed rollouts

The [replay diagnostic](../../../scripts/analysis/diagnose_libero_paraphrase_failures.py) checks four pairs from the completed test, using seed 3 and reset 14 for the middle-drawer and bowl-to-stove tasks under both backbones. These pairs were selected because the canonical instruction succeeded and the rewrite failed for both backbones. It replays both prompts, checks initial state and both camera hashes, and requires the archived success flag and step count to match. At every replayed step it evaluates the ten official LIBERO-Goal predicates in the original task scene. Goals already true at reset are tracked separately. The first eight executed commands and two-view GIFs are saved under `tmp/libero_paraphrase_behavior/`.

| Requested goal | Policy | Canonical goal step | Newly satisfied goal under rewrite | First-eight command MAE |
|---|---|---:|---|---:|
| Open middle drawer | GR00T | 131 | None of the ten goals | 0.0556 |
| Open middle drawer | Qwen | 133 | None of the ten goals | 0.0535 |
| Put bowl on stove | GR00T | 89 | Bowl on top of cabinet, step 278 | 0.0229 |
| Put bowl on stove | Qwen | 85 | Bowl on top of cabinet, step 250 | 0.0242 |

The first action differed in each pair despite a shared starting observation and sampling seed. Command MAE is descriptive and averages the seven simulator action channels in their native command space. Reaching another goal was observed for both bowl-to-stove failures. The drawer failures completed none of the ten benchmark goals, which leaves open whether the policy targeted a different drawer or failed to execute the intended opening. These selected replays do not estimate the prevalence of either behavior among all paraphrase failures.

```powershell
python scripts/analysis/diagnose_libero_paraphrase_failures.py
```
