# ALOHA pickup analysis

**GR00T's transfer advantage is concentrated at sustained pickup.** Sustained pickup means ten consecutive actions with the designated donor finger touching the cube off the table.

| Analysis | Result | Evidence |
|---|---|---|
| Held-out final benchmark, 400 actions | 52.2% GR00T vs. 28.7% Qwen across three seeds | [Seed-level results](../../evidence/benchmark/stage1_results.json) |
| Separate 560-action evaluation | 376 vs. 277 transfers across 600 matched seed–reset pairs. Starts where only one policy sustained pickup account for 82 of the 99 extra GR00T transfers. | [Per-path and subgroup tables](../../evidence/aloha/full_horizon_560/) |
| Equal time after pickup | 194/220 vs. 195/220 transfers when both lifted and each received 160 more actions. | [Cohort, per-seed counts, and plot](../../evidence/aloha/equal_pickup_time/) |

The equal-time result applies to starts where both reached sustained pickup. The analysis counts actions, and the repeated starts are clustered under three independently trained heads per backbone.

The [before-and-after handover table](../../README.md#equal-time-after-pickup) compares both deadlines on that same cohort. The [cube-position heat map](../../evidence/aloha/pickup_position/training_and_pickup_heatmap.png) pairs the 45 estimated project training positions with the difference in 400-action pickup outcomes. In each 3×3 cm cell, the color shows the GR00T minus Qwen pickup fraction, and the label shows the net pickup count over the number of matched trials. Rebuild it with `python scripts/analysis/plot_aloha_readme.py`.

## What the interventions show

On 29 selected local disagreements from 27 distinct physical resets, swapping the next eight saved right-arm and gripper commands transferred pickup in both directions on all 29 cases. The arm-only swap rescued 16 losing recipients and the gripper-only swap rescued 21. These groups overlap. All branches used the same 16 saved continuation actions, and 116 native/full controls passed the replay checks. [Branch records and control parity](../../evidence/aloha/sustained_pickup/command_swap/run_v1/) · [Per-case outcomes](../../evidence/aloha/sustained_pickup/command_swap/analysis_v1/per_case_component_outcomes.png)

A second test copied first-contact layer-16 vectors into the pre-contact cube-and-gripper region within each backbone. It kept the receiver robot state, instruction, and decoder noise fixed. Both heads changed their predictions more for the pickup region than for an equal-token-count quiet background patch. In closed-loop replay, however, both patches produced the same total sustained pickups within each policy.

| Policy | Native | Cube and gripper patch | Background patch |
|---|---:|---:|---:|
| GR00T | 11/28 | 11/28 | 11/28 |
| Qwen | 8/24 | 7/24 | 7/24 |

The 52 paths came from 33 distinct starts. Native branches matched the saved trace through pickup or through its end. The patched branches executed the first eight patched commands, then replanned with their own trained policy up to pickup or action 400. The patch changed some outcomes, but it provided no pickup advantage over the background control. These tests establish an effect of commands on selected starts and leave the feature mechanism open.

## Reproduce

Restore the original replay inputs and use the existing `vla` environment. The saved manifests identify the required trajectories, snapshots, checkpoints, and hashes. Build temporary results separately from the archived evidence.

| Analysis | Entrypoint |
|---|---|
| Equal time after pickup | `python scripts/analysis/run_aloha_equal_pickup_time_overlay.py --mode all` |
| Command swap plot | `python scripts/analysis/plot_aloha_component_command_swap.py` |
| Feature-patch inputs and inference | `python scripts/analysis/build_aloha_temporal_patch_inputs.py`, then `python scripts/analysis/run_aloha_temporal_feature_patch.py --smoke` and the same command without `--smoke` |
| Feature-patch simulator replay | `python scripts/analysis/run_aloha_temporal_patch_branches.py`, then `python scripts/analysis/summarize_aloha_temporal_patch_branches.py tmp/aloha_temporal_feature_patch/branches/branch_summary.csv` |

[Original detailed reports and protocol notes](https://github.com/FalightSK/frozen-vlm-control/tree/081f782/evidence/aloha)

## Loss follow-up

Both feature caches use the same 45 training and five validation demonstrations. Episode IDs identify the padded tail of each action chunk. Padding accounts for 1.875% of action slots in each split.

| Training objective | Error measured on flow velocity | Padding and averaging |
|---|---|---|
| Original MSE | Squared error | Average over all slots, including repeated tail actions. |
| Masked MSE | Squared error | Average over valid slots only. |
| LeRobot-style masked L1 | Absolute error | Set padded errors to zero and average over the full tensor. |

The third row borrows the reduction used by the historical LeRobot ACT checkpoint. ACT predicts joint actions directly and adds a KL term from its variational encoder. Our flow-matching heads predict velocity and have no variational encoder. The pilot changes the error and padding treatment together relative to original MSE.

| Cohort | Backbone | Original MSE | Masked MSE | Masked L1 |
|---|---|---:|---:|---:|
| Epoch 50, 50 development starts | GR00T | 8/50 | 7/50 | 12/50 |
| Epoch 50, 50 development starts | Qwen | 4/50 | 9/50 | 3/50 |
| Epoch 250, 200 held-out starts | GR00T | 99/200 (49.5%) | — | 126/200 (63.0%) |
| Epoch 250, 200 held-out starts | Qwen | 69/200 (34.5%) | — | 73/200 (36.5%) |

All arms use training seed 3. The epoch-250 heads trained from scratch for 35,000 updates each. Within each held-out comparison, the 200 reset IDs, simulator state hashes, environment seeds, and policy sampling seeds match. GR00T gained 50 starts and lost 23. Qwen gained 38 and lost 34. These are results for one trained pair per backbone. The 200 matched starts quantify rollout differences for those heads. Repeatability across training seeds remains open.

[Held-out pairs and run records](../../evidence/aloha/loss_followup/) · [Training and evaluation commands](../../scripts/README.md#reproduce-the-seed-3-masked-l1-pilot)

## Released LeRobot ACT reference

We ran LeRobot's evaluator at commit `3c0a209f9fac4d2a57617e686a7f2a2309144ba2` on both released ACT checkpoints. Each ran on the same 500 LeRobot reset seeds (1000–1499), in batches of 50, up to 400 actions, with CUDA and AMP disabled.

| Released checkpoint | Published raw count | Local count | Matching success labels |
|---|---:|---:|---:|
| LeRobot-trained ACT | 415/500 (83.0%) | 410/500 (82.0%) | 485/500 |
| Converted original ACT | 341/500 (68.2%) | 337/500 (67.4%) | 480/500 |

The local gap was 14.6 percentage points, close to the published 14.8 points. The full runs used a newer PyTorch build for the GPU, a PyPI Draccus build, and local checkpoint format adaptations. A separate check with the historical parser matched 48/50 LeRobot and 50/50 original ACT outcomes. These evaluations compare released policies with different training histories on a separate reset cohort from the frozen-VLM study. The source of the ACT gap remains open.

[LeRobot setup, checkpoint pins and paired results](../../evidence/aloha/loss_followup/lerobot_act/) · [Published model card](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)
