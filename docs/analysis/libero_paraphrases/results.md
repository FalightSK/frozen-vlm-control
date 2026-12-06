# LIBERO near-paraphrase results

## Protocol

For each of the ten LIBERO-Goal instructions, the frozen-backbone policy was run with its canonical wording and one existing near paraphrase from the local prompt bank. The two episodes used the same task reset, environment seed, policy sampling seed, epoch-120 checkpoint, and image views. The audit also checks that each task/start state and both view hashes match across all six trained heads. Every run used the same official goal and 400-step horizon. No training ran.

The ten near strings come from `data/libero/paraphrases.py`, not from newly authored prompts. Although `data/libero.__init__` re-exports the prompt bank, training examples derive `task_text` only from each canonical HDF5 filename in `data/libero/dataset.py`; no near variant is used to construct a training sample. For plate pushing, the preselected second near variant changes the verb to ‘slide’ and retains the stove-front destination. The bank's first near variant also contains that destination, so the selection is a locked choice, not a uniquely possible wording.

The matched cohort is two reset IDs (14, 34) × ten tasks × three training seeds × two backbones = 120 pairs / 240 episodes. These resets are repeated across models and seeds; they are not additional training replicates.

## Paired outcomes

`Canonical only` is a success on canonical wording and a failure on near wording. `Near only` is the reverse. These paired counts are more informative than comparing two unpaired success rates.

![Canonical versus near paired outcomes by task and backbone](paired_outcomes_by_task.png)

### Aggregate by backbone

| Backbone | Pairs | Canonical successes | Near successes | Both succeed | Canonical only | Near only | Both fail | Near minus canonical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GR00T | 60 | 58 | 55 | 54 | 4 | 1 | 1 | -3 |
| Qwen | 60 | 57 | 53 | 52 | 5 | 1 | 2 | -4 |

### By task and backbone (six matched pairs per row)

| Task | Backbone | Canonical | Near | Both succeed | Canonical only | Near only | Both fail |
|---|---|---:|---:|---:|---:|---:|---:|
| 0: middle drawer | GR00T | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 0: middle drawer | Qwen | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 1: bowl → stove | GR00T | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 1: bowl → stove | Qwen | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 2: wine → cabinet | GR00T | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 2: wine → cabinet | Qwen | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 3: bowl in drawer | GR00T | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 3: bowl in drawer | Qwen | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 4: bowl → cabinet | GR00T | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 4: bowl → cabinet | Qwen | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 5: plate → front | GR00T | 5/6 | 6/6 | 5 | 0 | 1 | 0 |
| 5: plate → front | Qwen | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 6: cheese → bowl | GR00T | 6/6 | 4/6 | 4 | 2 | 0 | 0 |
| 6: cheese → bowl | Qwen | 5/6 | 3/6 | 3 | 2 | 0 | 1 |
| 7: turn on stove | GR00T | 6/6 | 4/6 | 4 | 2 | 0 | 0 |
| 7: turn on stove | Qwen | 6/6 | 4/6 | 4 | 2 | 0 | 0 |
| 8: bowl → plate | GR00T | 6/6 | 6/6 | 6 | 0 | 0 | 0 |
| 8: bowl → plate | Qwen | 5/6 | 5/6 | 4 | 1 | 1 | 0 |
| 9: wine → rack | GR00T | 5/6 | 5/6 | 5 | 0 | 0 | 1 |
| 9: wine → rack | Qwen | 5/6 | 5/6 | 5 | 0 | 0 | 1 |

### By training seed and backbone (20 matched pairs per row)

| Backbone | Seed | Canonical | Near | Both succeed | Canonical only | Near only | Both fail | Canonical replay agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GR00T | 3 | 20/20 | 19/20 | 19 | 1 | 0 | 0 | 20/20 |
| GR00T | 4 | 19/20 | 18/20 | 17 | 2 | 1 | 0 | 20/20 |
| GR00T | 5 | 19/20 | 18/20 | 18 | 1 | 0 | 1 | 20/20 |
| Qwen | 3 | 18/20 | 17/20 | 16 | 2 | 1 | 1 | 20/20 |
| Qwen | 4 | 20/20 | 19/20 | 19 | 1 | 0 | 0 | 20/20 |
| Qwen | 5 | 19/20 | 17/20 | 17 | 2 | 0 | 1 | 20/20 |

### Canonical replay check

The fresh canonical replay agreed with the archived final-test success flag on **120/120 pairs**.
All canonical success flags match the archived results. Initial state and both camera-view hashes also match within each canonical/near pair.

Detailed tables are in `per_seed_task.csv`, `per_task_backbone.csv`, and `per_seed_backbone.csv`. The summary JSON stores pair counts, prompt/source hashes, and checkpoint provenance.

## Interpretation and scope

A canonical-only pair is direct evidence that the mild wording change changed success on that same start; a near-only pair is an improvement under the new wording. The overall net count is descriptive and should be read alongside per-seed/task rows because tasks may differ. The test measures robustness to one near rewording per familiar goal, not arbitrary paraphrases, new tasks, or broad language generalization beyond this prompt bank. It does not identify whether a failure came from tokenization, frozen language features, or the action head.

Recreate the report with `python scripts/analysis/summarize_libero_paraphrases.py --run-dir asset/durable/analysis/libero_paraphrases_v1 --output-dir docs/analysis/libero_paraphrases`.
