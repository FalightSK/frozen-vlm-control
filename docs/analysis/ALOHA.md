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
