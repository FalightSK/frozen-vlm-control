# Fairness and validity audit

## Comparison and statistical units

The primary comparison is between two released frozen endpoints with matched head architectures and fixed final epochs within each benchmark. The provenance audit verifies all twelve evaluation checkpoints and their locked final records. Reset cohorts and policy sampling are paired between backbones. Training seeds 3, 4, and 5 are the independent head-training replicates. Rollout starts measure reset variation. Checkpoints and rollout counts from one head do not add training replicates. Keep the epoch-100 ALOHA and development-selected LIBERO evidence separate from the progression tests.

Report all three paired gaps. ALOHA's gaps are +15.0, +24.5, and +31.0 percentage points. LIBERO's are −0.75, −3.0, and +3.75. The paired reset bootstrap is conditional on the trained heads. LIBERO's 1,078/1,200 tie is a descriptive equality on the tested cohort. Task-level differences, reset-distance bands, and selected mechanism diagnostics are exploratory. The endpoint comparison cannot isolate a particular pretraining stage. The benchmarks also differ in embodiment, observations, task, and action space.

## Claims to use

| Finding | Supported claim | Main validity limit |
|---|---|---|
| ALOHA stages | The gap is visible by scored contact off the table (503 vs. 446 per 600) and is larger at sustained pickup (407 vs. 281). | Stages describe behavior. Conditional conversion among runs that reached a stage selects a post-reset subgroup. |
| ALOHA position | On the original 3 cm grid, the sustained-pickup lead is +28.0 points with zero recorded training demos and +16.2 points in cells with a demo. | The coverage interaction changes direction with grid size or origin. Sparse cells and estimated demonstration positions limit spatial inference. |
| LIBERO instruction swap | With a matched start and sampling seed, both policies can switch to another familiar requested goal. | The check covers two goals that exchange both object and destination. It does not quantify reliance on images or robot state, support unseen-language claims, or establish a difference in language adaptation. |

The coverage check used 45 estimated training positions and 200 unique final-test resets, each evaluated under all three training seeds. For each of 16 grids (2, 3, 4, and 5 cm, with zero or half-cell shifts along each axis), we compared the mean paired pickup gap in zero-demo cells against the mean in occupied training cells. The zero-demo gap was larger in 11 grids and smaller in five. For the original 3 cm grid, a 10,000-draw bootstrap resampling physical starts jointly across both models and all seeds gave a conditional 95% percentile interval of about +0.3 to +23.0 points for the +11.7-point difference. The grid sensitivity is more informative for the coverage claim than that single-grid interval.

The LIBERO swapped goals were met on 197/240 GR00T and 202/240 Qwen rollouts. These use matched wide-scene initial image and simulator hashes, the same sampling seed, and the alternative goal for scoring. Original-goal wins under the swap were zero before the protocol stopped. The original final-test rollouts provide the canonical comparison. A fresh two-direction crossover scored against both goal predicates over a common horizon would strengthen the goal-choice analysis.

## Repository evidence

The tracked seed summaries and provenance manifests identify the locked inputs. The raw final-test JSON files are currently ignored by Git. For a portable audit, publish compact row-level outcomes and the scripts needed to regenerate the main counts and plots, plus hashes and a retrieval location for larger inputs. Keep the training-position map and coverage claims distinguishable from the stronger matched behavioral result.

[Results summary](../../docs/RESULTS.md) · [Checkpoint and record audit](../../docs/analysis/provenance/progression_integrity_audit.json) · [Instruction-swap data](../../docs/analysis/stage3/stage3_instruction_sensitivity.csv)
