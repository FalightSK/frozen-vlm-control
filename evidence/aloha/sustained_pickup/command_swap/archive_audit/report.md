# ALOHA command-swap archive audit

This audit keeps different archived cohorts separate. It verifies source CSV hashes against each study's manifest, and checks file sizes where the source manifest records them. It does not run a simulator, model, or training job.

## What is and is not comparable

| Archive | Sample unit | Coverage | Command intervention | Main outcome / limitation |
|---|---|---|---|---|
| `donor_action_window` | 29 seed-reset case comparisons across 27 physical reset hashes | 20 original 560-action GR00T-only and 9 Qwen-only; selected after local native 24-action disagreement | Existing swaps changed all donor channels over actions 1–8, 1–4, or 5–8 | Local S10 by 24 actions; no arm-only or gripper-only factors in this 29-case cohort |
| `command_factor_v1` | 88 case/noise pairs over 10 reset hashes | Historical native-discordant subset is 6 rows across 5 reset hashes, outcome-exposed | Donor arm, donor gripper, combined donor arm+gripper, remaining-hand control | S10 by 24 actions; has component factors, but is a different archive and cannot be pooled with the 29 cases |
| `lift_command_swap` | 13 distinct archived starts (5/5/3 by original group) | Anchored immediately before the source-supported-lift chunk | Arm-only, gripper-only, or both for 8 actions, then 16 archived actions | Post-table supported lift / S10; lift count stays the same across factors within each original group |
| `pregrasp_closed_loop` | 13 starts (5/5/3), fork screened before any finger touched the cube | Different starts and a 48-action closed-loop horizon | First chunk factor swap, followed by native replanning | Only a few branches lift or reach S10 in-window; no official handovers. Sparse endpoint events make it weak for identifying factors |

The **specific missing comparison** was arm-only versus gripper-only substitution on the **same 29 local-discordance cases** and same first-eight-action decision window. The old 88-pair study contains those factors but not on the 29-case cohort. The 13-start pilots also contain components, but they use different selection rules, fork points, suffix/replanning rules, and endpoints.

## Existing 29-case full and half-window swaps

`donor_window_29_by_factor.csv` reports each recipient direction separately. In the full first-eight donor swap, all 29 cases had both a rescue of the locally native-losing recipient and a loss of the locally native-winning recipient: **20/20** in the 560-action GR00T-only group and **9/9** in the Qwen-only group. The prior 1–4 and 5–8 windows yielded reciprocal changes in 7/29 and 4/29 cases, respectively. These facts establish that the copied command window can flip local S10 under this replay setup; they do not say whether the arm or gripper commands carry the difference.

## Historical 88-pair arm/gripper results

The 88-pair decision table remains in `legacy_88_factor_decision_table.csv`. It reports recipient rescue/loss counts versus that recipient's own native branch. Across all 88 pairs, GR00T recipient rescue/loss counts were gripper 3/5, arm 2/5, and arm+gripper 1/5; Qwen recipient counts were 6/5, 6/4, and 5/1. The historical six-discordance subset gives different and much smaller counts (see its separate rows in the CSV). Neither result estimates component effects on the 29-case cohort.

## Older lift and pre-grasp pilots

`legacy_13_pilot_outcomes.csv` preserves each pilot's own denominator and endpoints. In the lift pilot, supported-lift counts by original group did not vary across native/gripper/arm/full conditions (GR00T-only 10/10 branch rows, Qwen-only 8/10, Both 6/6; each row includes both recipient heads). The pre-grasp closed-loop pilot had very few supported lifts within its 48-action window and no official handovers. These are not valid baselines for the 29-case component comparison; they answer different selected-start questions and cannot replace its missing same-cohort factors.

## Reproduction and source hashes

Run `python scripts/analysis/audit_aloha_command_swap_archives.py`. The script refreshes its own recognized audit output and refuses an unrecognized destination. It validates consumed source-file hashes against the archived manifests before summarizing.
