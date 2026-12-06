# LIBERO-Goal paraphrase comparison across all ten tasks

This report compares the existing near paraphrase with one additional paraphrase for each task. The additional wording differs by varying amounts. Each comparison uses the same canonical episode and the same model, training seed, task, reset ID, checkpoint, and sampling seed.

## How to read the figure

Each cell summarizes six matched policy episodes for one task and model: three training seeds times two reset IDs. `+` counts episodes that failed with canonical wording but succeeded after rewording. `−` counts episodes that succeeded with canonical wording but failed after rewording. Cell color shows gains minus losses.

![Paired wording changes across all ten tasks](task_transitions.png)

## Aggregate paired results

| Model | Wording condition | Pairs | Canonical successes | Reworded successes | Both succeed | Canonical only | Reworded only | Both fail | Net change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GR00T | Near paraphrase | 60 | 58 | 55 | 54 | 4 | 1 | 1 | -3 |
| GR00T | Additional paraphrase | 60 | 58 | 26 | 25 | 33 | 1 | 1 | -32 |
| Qwen | Near paraphrase | 60 | 57 | 53 | 52 | 5 | 1 | 2 | -4 |
| Qwen | Additional paraphrase | 60 | 57 | 24 | 24 | 33 | 0 | 3 | -33 |

## Training seed results

These are the independent head-training replicates. Each seed contributes 20 matched task/reset pairs per model. The same two reset IDs recur across seeds, so the 60 rows per model are not 60 independent environment starts.

| Model | Seed | Canonical | Near paraphrase | Additional paraphrase | Near net change | Additional net change |
|---|---:|---:|---:|---:|---:|---:|
| GR00T | 3 | 20/20 | 19/20 | 11/20 | -1 | -9 |
| Qwen | 3 | 18/20 | 17/20 | 8/20 | -1 | -10 |
| GR00T | 4 | 19/20 | 18/20 | 8/20 | -1 | -11 |
| Qwen | 4 | 20/20 | 19/20 | 8/20 | -1 | -12 |
| GR00T | 5 | 19/20 | 18/20 | 7/20 | -1 | -12 |
| Qwen | 5 | 19/20 | 17/20 | 8/20 | -2 | -11 |

## Scope

The result tests these ten specific rewordings on the familiar task goals. The amount of wording change varies by prompt. It measures whether each trained policy keeps succeeding with these formulations. It does not test new goals or unrestricted language understanding. Per-task counts are descriptive, with six pairs per task and model. Compare model-level robustness using the three seed results, not all episodes as independent replications.
