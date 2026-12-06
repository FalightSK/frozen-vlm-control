# What remains of the ALOHA R4 gap by action 560

This audit reuses the completed 560-action paired-path table and its 715 saved continuations. It ran no training, model inference, simulator rollout, or new policy action. Each physical start is represented under six independently trained heads (three training seeds per backbone); starts, not trajectories within one head, are the matched conditions.

**Finding.** Among the 233 starts where exactly one backbone reached S10 by action 560, GR00T recorded R4 on **135** starts and Qwen on **53**, a net **+82** R4 difference. Only discordant R4 outcomes change this net: see the both/one/neither counts below. The table classifies the S10-losing policy by its first exact donor-finger/cube contact, not by a reward code.

Across all 600 matched starts, the 560-action R4 totals are GR00T 376 and Qwen 277 (+99). Exactly-one-S10 starts account for +82 of that gap; both-S10 starts account for +17, and neither-S10 starts for 0. The +82 subgroup is therefore most of the total gap, not the whole gap.
Every R4 in the 1,200 joined paths followed an earlier S10 confirmation; none occurred before or on the confirmation action.

## The 233 exactly-one-S10 matched starts

S10 is the tenth action in a run of ten consecutive right/donor-finger–cube contact steps with no cube/table contact. The paired-path table stores this confirmation action; the archived event metric's `sustained_pickup_step_10` stores the run onset. The join verifies confirmation = onset + 9 for every S10 already present by action 400. The losing policy is classified as no exact donor contact through 560; first contact on actions 1–400 but no S10 by 560; or first contact on actions 401–560 but no S10 by 560. R4 is the task's receiver-side success reward. These are outcome counts, not a claim that every S10-discordant start contributes an R4 difference.

| S10 winner | Losing policy's first donor contact | Pairs | Both R4 | GR00T-only R4 | Qwen-only R4 | Neither R4 | Net GR00T−Qwen R4 |
|---|---|---:|---:|---:|---:|---:|---:|
| GR00T | No donor contact by 560 | 62 | 0 | 57 | 0 | 5 | +57 |
| GR00T | Donor contact by 400; no S10 by 560 | 82 | 0 | 70 | 0 | 12 | +70 |
| GR00T | First donor contact after 400; no S10 by 560 | 8 | 0 | 8 | 0 | 0 | +8 |
| Qwen | No donor contact by 560 | 21 | 0 | 0 | 16 | 5 | -16 |
| Qwen | Donor contact by 400; no S10 by 560 | 60 | 0 | 0 | 37 | 23 | -37 |
| Qwen | First donor contact after 400; no S10 by 560 | 0 | 0 | 0 | 0 | 0 | +0 |

### Net R4 contribution by losing-policy contact category

Each pair contributes +1 only for GR00T-only R4, −1 only for Qwen-only R4, and 0 for both or neither. Pooling across which backbone reached S10 first gives:

| Losing policy's first donor contact | Pairs | Both R4 | GR00T-only R4 | Qwen-only R4 | Neither R4 | Net GR00T−Qwen |
|---|---:|---:|---:|---:|---:|---:|
| No donor contact by 560 | 83 | 0 | 57 | 16 | 10 | +41 |
| Donor contact by 400; no S10 by 560 | 142 | 0 | 70 | 37 | 35 | +33 |
| First donor contact after 400; no S10 by 560 | 8 | 0 | 8 | 0 | 0 | +8 |

These pooled contributions are +41 (no contact), +33 (contact by 400), and +8 (first contact after 400), summing to +82. Contact before S10 without later S10 does not say whether the loss was a failed grasp, a dropped cube, or a brief table recontact; this accounting does not identify the physical cause.

### Per training seed and S10-win direction

| Seed | S10 winner | Pairs | Both R4 | GR00T-only | Qwen-only | Neither | Net GR00T−Qwen |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | GR00T | 45 | 0 | 38 | 0 | 7 | +38 |
| 3 | Qwen | 22 | 0 | 0 | 16 | 6 | -16 |
| 4 | GR00T | 54 | 0 | 52 | 0 | 2 | +52 |
| 4 | Qwen | 36 | 0 | 0 | 19 | 17 | -19 |
| 5 | GR00T | 53 | 0 | 45 | 0 | 8 | +45 |
| 5 | Qwen | 23 | 0 | 0 | 18 | 5 | -18 |

The seed rows are descriptive: three independently trained heads per backbone are the training-seed replicates. The 233 start pairs are not 233 independent training replicates.

## Paths that first reached S10 after action 400

There are **77** such paths; all had observed donor contact: 55 first contacted by action 400, 22 first contacted after action 400, and 0 with no contact. The following interval counts actions from first exact donor contact through the S10 confirmation action, inclusive; it is not a continuous grip-duration measure and may include interruptions. Available actions means `560 − S10 confirmation action`; it is opportunity remaining under the cutoff, not additional observed execution after the episode ended.

| Model | Seed | Late S10 paths | First donor contact ≤400 | First donor contact 401–560 | No contact | R4 by 560 | Contact→S10 actions, median [min, max] | Actions left after S10, median [min, max] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GR00T | 3 | 5 | 5 | 0 | 0 | 1 | 336 [307, 371] | 86 [62, 124] |
| GR00T | 4 | 1 | 1 | 0 | 0 | 1 | 307 [307, 307] | 138 [138, 138] |
| GR00T | 5 | 5 | 5 | 0 | 0 | 0 | 327 [299, 370] | 94 [41, 145] |
| Qwen | 3 | 24 | 19 | 5 | 0 | 10 | 274.0 [10, 402] | 112.0 [24, 156] |
| Qwen | 4 | 25 | 16 | 9 | 0 | 6 | 286 [10, 418] | 82 [6, 154] |
| Qwen | 5 | 17 | 9 | 8 | 0 | 5 | 89 [10, 375] | 114 [27, 158] |

| Model | Late S10 paths | First donor contact ≤400 | First donor contact 401–560 | No contact | R4 by 560 | Contact→S10 median [min, max] | Actions left after S10 median [min, max] |
|---|---:|---:|---:|---:|---:|---:|---:|
| GR00T | 11 | 11 | 0 | 0 | 2 | 333 [299, 371] | 94 [41, 145] |
| Qwen | 66 | 44 | 22 | 0 | 21 | 197.5 [10, 418] | 107.0 [6, 158] |

![R4 outcomes for exactly-one-S10 starts and late-S10 timing](remaining_gap_and_late_s10.png)

## Contact and censoring definitions

First donor contact is exact geometry contact between `red_box` and `vx300s_right/10_right_gripper_finger` in the saved episode replay. For original 400-action paths the first-contact action comes from `first_source_contact_step` in the 1,200-row saved contact-replay table. For original timeouts, the 715 saved continuations replay the archived prefix and record first contact through action 560; each continuation contact was checked against the archived contact metric, and no continuation-only contact was reported at or before 400. Contact is not inferred from reward. Original paths ended at R4 or their 400-action limit; continuations that did not reach R4 were observed to action 560. In Gymnasium terminology, reaching the configured time limit is truncation, distinct from natural environment termination ([TimeLimit documentation](https://gymnasium.farama.org/main/api/wrappers/misc_wrappers/)).

## Reproduction and provenance

From the repository root in the existing analysis environment:

```powershell
C:\Users\SK\miniconda3\envs\vla\python.exe scripts/analysis/audit_aloha_full_horizon_560.py
```

The script verifies the archived 1,200-path event-replay manifest, all its recorded source/output hashes, the cohort lock and matched reset hashes, all 715 continuation receipts and their 400-action prefix-parity flags, and consistency with `paired_paths.csv` before writing results. The complete join is in `joined_path_audit.csv`; pair-level rows and seed summaries are linked below. `provenance_manifest.json` records input/output sizes and SHA-256 digests. The source caches, checkpoints, traces, and raw continuations are ignored durable data; the analysis script and this report/figure/CSV outputs are project files.

[Pair-level exactly-one-S10 rows](exact_one_s10_pairs.csv) · [Contact-category counts by seed/direction](exact_one_s10_by_loser_contact.csv) · [Pooled R4 contribution by contact category](exact_one_s10_contact_contributions.csv) · [Seed/direction totals](exact_one_s10_by_seed_direction.csv) · [Late-S10 paths](late_s10_paths.csv) · [Full joined audit](joined_path_audit.csv)
