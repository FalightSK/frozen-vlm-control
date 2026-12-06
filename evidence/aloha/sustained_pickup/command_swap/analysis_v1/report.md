# ALOHA arm/gripper command-swap result

![Per-start recipient outcomes after component swaps](per_case_component_outcomes.png)

## What the test compared

This is a same-state archived-action replay on **29 seed-reset cases** selected from native 24-action S10 disagreements. They cover **27 distinct physical reset hashes** (the same two starting positions appear under another training seed). The groups are 20 cases where GR00T was the local native S10 winner and 9 where Qwen was the local native winner. All 29 local winners match the original 560-action winner label, but the plot uses the local 24-action label to define rescue and loss.

For each case, both recipients were run with native commands, the full donor arm+gripper swap, arm-only swap (action dimensions 7–12), and gripper-only swap (dimension 13). The first 8 commands were selected from the cached predictions; each branch then used the same 16 archived continuation actions. Dimensions 0–6 stayed with the recipient. No inference or training occurred in this run.

The first 116 native/full controls replayed exactly: all 24 integration-state hashes and contact, table-contact, reward, geometric-lift, and S10 summaries passed. This parity check validates the archived replay for these cases; component branches are then compared under the same saved fork and suffix.

## What changed the pickup outcome

| Swapped commands | Native-losing recipient rescued | Native-winning recipient lost | Both changes in the same case |
|---|---:|---:|---:|
| arm only | 16/29 | 8/29 | 4/29 |
| gripper only | 21/29 | 13/29 | 9/29 |
| full 8 action swap | 29/29 | 29/29 | 29/29 |

The whole donor chunk reversed the local S10 outcome on every selected case. Arm-only and gripper-only swaps each rescued some losing recipients, but a single component did not explain every reversal. Gripper-only produced more rescues than arm-only (21 vs. 16), and also more losses of the local winner (13 vs. 8). The result supports a contribution from both movement and gripper commands in this selected replay set; it does not identify a universal one-factor explanation.

The next table asks a narrower question: which component alone rescued the locally losing recipient? The columns partition each local-winner group; “neither” means neither isolated component rescued, while the full arm+gripper swap did.

| Local native winner group | Arm-only rescues | Gripper-only rescues | Both rescue | Neither component rescues; full swap rescues |
|---|---:|---:|---:|---:|
| GR00T only (n=20) | 2 | 6 | 8 | 4 |
| Qwen only (n=9) | 2 | 3 | 4 | 0 |

For GR00T-native-winning starts, 8/20 were rescued by both isolated components, 2 only by arm, 6 only by gripper, and 4 by neither alone. For Qwen-native-winning starts, the corresponding counts were 4/9, 2, 3, and 0. A rescue does not imply a reciprocal loss in the other recipient on that same start; the separate per-start plot shows both recipient directions.

## Reading the figure

Each row is one case and each column is one command factor. The two cells show what happened to the GR00T and Qwen recipient, starting from the same fork. `R` means the recipient that failed natively now attained S10; `L` means the native winner lost S10; `S` and `F` mean success and failure stayed the same. These are outcome-conditioned cases, so counts describe the selected cases and are not population estimates.

Six starts had a residual table-free donor-contact streak of 1–3 steps at the fork. The run reports both carried-forward and fresh post-fork S10; their Boolean outcomes matched on all 232 branches. This rules out a result that only counts the carried streak, but the forks are pre-S10 rather than universally pre-contact. Interpret this as sustained-pickup behavior around S10, not as an estimate of initial grasp acquisition.

## Relation to earlier archives

The older donor-window follow-up had full and half-window swaps on these 29 local-disagreement cases, but did not separate arm from gripper. The historical 88-pair component-factor archive had arm/gripper factors on a different cohort (88 case/noise pairs, 10 physical reset hashes, with a historical six-discordance subset across five hashes); it is not pooled here. The separate 13-start lift and pre-grasp pilots also used different forks and outcome windows. See the [archive audit](../archive_audit/report.md) for their separate counts and limits.

Two control-parity-verified examples are available: [Qwen-native winner case](../example_clips/s3_start10056_qwen_GR00T_four_branches.gif) and [GR00T-native winner case](../example_clips/s3_start10078_gr00t_Qwen_four_branches.gif). These are illustrative cases, not additional samples.

## Reproduction

Run `python scripts/analysis/plot_aloha_component_command_swap.py`. It verifies the source run manifest and control parity, refreshes its own recognized output, and refuses an unrecognized destination. See `run_v1/README.md` for the exact command-swap protocol.
