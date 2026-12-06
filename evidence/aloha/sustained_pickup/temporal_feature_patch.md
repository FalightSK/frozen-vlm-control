# ALOHA visual feature patch at first contact

This probe tests whether changing the visual representations around the cube and the donor gripper changes the next pickup commands. Each policy uses its own frozen backbone and its own trained adapter and decoder. Both policies receive the same pair of camera frames for a case.

## What changes within a prediction

1. Replay the archived episode from its original reset. Use a pre-contact policy observation as the receiver. Use the first verified contact frame with the cube still touching the table as the source. A source frame between two policy calls is a replay observation.
2. Encode both images with the same backbone. In the receiver's layer-16 tensor, copy the source vectors at the image-token positions that cover the cube and donor fingers. Keep all other tokens in place. Repeat with an equally sized background region and with an identity patch to check the implementation.
3. Hold the receiver's robot state, instruction, decoder noise, and head weights fixed. Compare adapter outputs and the first eight arm and gripper targets with the unchanged receiver prediction. The reverse patch is a separate comparison against its own unchanged baseline.

Layer-16 image tokens contain context from other parts of the image. This test changes a subset of vectors within a policy and measures the resulting command changes. Establishing that those changes help sustained pickup requires a separate verified command replay. The sample consists of eligible archived cases, so its command effects should be reported by outcome group and physical reset as well as by policy.

## Input audit

The locked set has 40 matched starts and two archived policy paths per start. The frame gate retained 52 of 80 paths. The counts below are source trajectories, and both backbones are queried on the exact same frames for each eligible trajectory.

| Original sustained-pickup outcome | GR00T source paths | Qwen source paths | Starts with both paths eligible |
|---|---:|---:|---:|
| Both | 3 | 3 | 1 |
| GR00T only | 8 | 6 | 5 |
| Qwen only | 8 | 5 | 4 |
| Neither | 9 | 10 | 9 |

The Both group has only one start with two eligible paths, in the development split. Paths from the same reset are repeated observations. The input manifest records exclusions, image and state hashes, the joint actions used to replay each path, and the green cube-and-fingers and blue background rectangles in the saved overlays. The actual intervention selects discrete cells from the model's image-token grid.

## Offline results

The full CUDA run queried 52 source paths from 33 distinct physical resets with both backbones and six conditions. All 52 source-policy predictions exactly reproduced the archived first eight actions. Every identity patch preserved the original predicted action chunk.

| Policy | Donor command | Background median change | Pickup region median change | Resets with larger pickup-region change |
|---|---|---:|---:|---:|
| GR00T | Arm (rad) | 0.000060 | 0.000437 | 33/33 |
| Qwen | Arm (rad) | 0.000053 | 0.000376 | 30/33 |
| GR00T | Gripper target | 0.000168 | 0.000954 | 30/33 |
| Qwen | Gripper target | 0.000180 | 0.000604 | 29/33 |

The table averages the absolute change across the first eight predicted commands within each source path, averages eligible paths within physical reset, and takes the median across resets. Subtracting the background response from the pickup-region response, the GR00T gripper-change magnitude was larger than Qwen's on 13/17 development resets and 11/16 pattern-check resets. The arm-change magnitude was larger on 8/17 and 6/16, respectively. These are descriptive comparisons of change magnitude. The background region was selected for low visual change, and equal token counts do not equate the size of the feature perturbation. The results show pickup-region sensitivity in both policies. The predictions were not executed, so this test does not establish that the gripper response helps GR00T complete pickup.

## Simulator pickup outcomes

For each eligible archived source path, reproduce its pre-contact dispatch from the original reset. Compare three branches of the same source policy: its unchanged eight commands, its eight background-patched commands, and its eight pickup-region-patched commands. After those commands, use the source policy to replan from each branch's new observations with the same sampling-noise schedule. Score fresh sustained pickup from ten consecutive post-action states with the official right-donor finger in contact and the cube off the table. End each branch at its first sustained pickup or the same 400-action cap of the archived command paths. The original selection groups come from the separate 560-action records.

The full run covered 52 eligible source paths from 33 physical reset hashes. It executed 156 branches. All 52 unchanged branches reproduced the saved action, state, reward, and fresh-S10 endpoint through the first S10 event or saved trace end. The selected source group labels come from the separate 560-action benchmark; the native parity gate compares against the saved 400-action path.

| Policy | Native fresh S10 | Cube-and-gripper patch | Background patch | Outcome changes from native |
|---|---:|---:|---:|---|
| GR00T | 11/28 | 11/28 | 11/28 | Both patches: 1 gain and 1 loss |
| Qwen | 8/24 | 7/24 | 7/24 | Cube/gripper: 2 gains and 3 losses. Background: 1 gain and 2 losses |

Both patches had the same net effect on the number of sustained pickups for each policy. They changed some individual outcomes, and the specific starts that flipped were not identical. Among starts where both native and patched branches reached S10, GR00T reached it earlier on 7 starts, later on 1, and at the same action on 2 under the cube-and-gripper patch. The background patch gave 6 earlier, 3 later, and 1 same. For Qwen, the cube-and-gripper patch gave 2 earlier and 3 later successes, while the background patch gave 4 earlier and 2 later. These timing counts include only starts successful under both conditions.

This test shows that changing the contact-region features can change closed-loop pickup on some selected starts. It does not show a better aggregate pickup outcome than the background patch, so it does not explain why GR00T has higher benchmark success. The branches ended at first sustained pickup or the 400-action cap. They were not used to compare final handover success.

The smoke test replayed one physical reset with both source trajectories. Its native branches reproduced sustained pickup at action 252 for GR00T and 331 for Qwen. It was an implementation check. The full 52-path counts above are the analysis result.

## Reproduction

From the repository root, run the following in the existing `vla` environment. The generated images, inference tensors, metrics, and plot go under the Git-ignored `tmp/` directory.

```powershell
python scripts/analysis/build_aloha_temporal_patch_inputs.py
python scripts/analysis/run_aloha_temporal_feature_patch.py --smoke
python scripts/analysis/run_aloha_temporal_feature_patch.py
python scripts/analysis/plot_aloha_temporal_feature_patch.py tmp/aloha_temporal_feature_patch/inference/per_case_adapter_action_metrics.csv tmp/aloha_temporal_feature_patch/plots
python scripts/analysis/run_aloha_temporal_patch_branches.py --output tmp/aloha_temporal_feature_patch/branches_full_v1
python scripts/analysis/summarize_aloha_temporal_patch_branches.py tmp/aloha_temporal_feature_patch/branches_full_v1/branch_summary.csv --output-dir tmp/aloha_temporal_feature_patch/branches_full_v1/summary
```

The summary plot, per-group transitions, official-success counts, and S10 timing table are written under `tmp/aloha_temporal_feature_patch/branches_full_v1/summary/`. The simulator branches stop at sustained pickup or the 400-action cap, so they do not test handover success.
