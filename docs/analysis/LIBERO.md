# LIBERO language analysis

**Both policies respond to instructions, and both are sensitive to how familiar goals are phrased.** Canonical LIBERO-Goal benchmark means were 89.8% for each backbone across three training seeds.

## Same goal, different wording

The test covers all ten tasks, two held-out starts per task, three training seeds, and both backbones. Each paraphrase is paired with its canonical episode using the same checkpoint, state, two camera views, and policy sampling seed. The repeated starts do not add independent training replicates.

| Policy | Canonical | Earlier near rewrite | Additional rewrite | Additional rewrite losses / gains |
|---|---:|---:|---:|---:|
| GR00T | 58/60 | 55/60 | 26/60 | 33 / 1 |
| Qwen | 57/60 | 53/60 | 24/60 | 33 / 0 |

Both policies dropped in every seed under the additional rewrites, with no clear backbone advantage on these prompts. The plot counts matched starts gained and lost relative to canonical wording.

![Gained and lost successes across all ten tasks](../../evidence/libero/paraphrases/strong/task_transitions.png)

[Exact prompts](../../evidence/libero/paraphrases/strong_prompt_manifest.json) · [Paired results](../../evidence/libero/paraphrases/strong/matched_pairs.csv) · [Per-seed counts](../../evidence/libero/paraphrases/strong/by_training_seed.csv)

## What happened in four selected failures

We replayed both policies on two tasks at training seed 3 and reset 14. The original instructions succeeded and the rewrites failed. Replays matched all eight archived outcomes and step counts. The same starting observations produced different first actions under the rewritten prompts.

| Requested goal | Canonical | Additional rewrite |
|---|---|---|
| Bowl on stove | Both policies reached the requested goal | Both satisfied the bowl-on-cabinet goal instead |
| Open the middle drawer | Both policies reached the requested goal | Neither satisfied any of the ten benchmark goals |

The replay establishes that wrong-goal behavior occurred on selected failures. The diagnostic does not estimate how often it occurred across the full test. The benchmark score alone cannot distinguish wrong-goal behavior from failed execution.

## Reproduce

Use the existing `vla_libero` environment. From the repository root:

- Rebuild the figures and tables from the archived runs with `python scripts/analysis/summarize_libero_strong_paraphrases.py`. Outputs go under `tmp/libero_paraphrase_summary/`.
- For a fresh rollout run, use `python scripts/analysis/run_libero_strong_paraphrases.py --prompt-manifest evidence/libero/paraphrases/strong_prompt_manifest.json --output-dir tmp/libero_paraphrase_replay --preflight`. Repeat without `--preflight`, then point the summarizer's `--new` argument at the fresh `paired_comparisons.csv` and use a separate `--output`.
- Reproduce the four behavioral replays with `python scripts/analysis/diagnose_libero_paraphrase_failures.py`. GIFs and action traces go under `tmp/libero_paraphrase_behavior/`.

[Original detailed wording reports](https://github.com/FalightSK/frozen-vlm-control/tree/081f782/evidence/libero/paraphrases)
