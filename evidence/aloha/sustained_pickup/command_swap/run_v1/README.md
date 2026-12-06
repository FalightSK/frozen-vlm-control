# ALOHA arm-only and gripper-only command swaps

This is a bounded follow-up on archived same-state branches. It reuses the existing 29 native 24-action S10 discordances, both cached 16-step model predictions, and the exact same saved 16-action continuation for every branch. It does not run model inference, train a model, or create a new benchmark policy rollout. The simulator is replayed from the archived fork to verify controls and test the component swaps.

## Population and labels

The cohort contains 29 seed-reset cases from the 192 archived same-state replays. These cases have opposite local native S10 outcomes. They correspond to 27 unique physical reset hashes because two positions recur under different training seeds; the 29 cases are not 29 independent physical positions. `original_winner_560` remains separate from `local_native_winner_group`, which is assigned from the two native 24-action outcomes at this fork.

Each fork has a carried partial S10 streak of 0–9 steps when present. The primary S10 endpoint carries that saved streak forward. The `new_postfork_only_s10_status` field resets it to zero and reports whether the branch produced ten new table-free donor-finger contact actions. A carried-forward success is not described as a fresh pickup.

## Branches

Every case has both recipient directions for four factors: native control; the archived full right-arm-plus-gripper swap; right-arm-only swap of dimensions 7–12; and right-gripper-only swap of dimension 13. Dimensions 0–6 always stay with the recipient. The first eight commands use the cached policy chunks; actions 9–24 always use the identical saved source suffix. No alternate model actions are inferred during this run.

## Control validation

The runner replayed 116 native/full control branches. Each must match its archived branch on all 24 integration-state hashes, donor contact, cube/table contact, reward and geometric-lift steps, plus S10/lift summary outcomes before component branches can be interpreted. See `control_parity.csv` for per-case comparisons.

## Oriented outcomes

`rescue` means the locally native-losing recipient reaches the carry-forward S10 endpoint after receiving the other head's selected commands. `loss` means the locally native-winning recipient misses it after that swap. `factor_effect_summary.csv` counts local-loser rescues, local-winner losses and reciprocal transfers by component. These are interventions on selected cached action commands, not a causal isolation of frozen VLM features.

| Factor | Rescues | Losses | Reciprocal transfers | Seed-reset cases | Unique physical reset hashes |
|---|---:|---:|---:|---:|---:|
| full_8_action_swap | 29 | 29 | 29 | 29 | 27 |
| arm_only | 16 | 8 | 4 | 29 | 27 |
| gripper_only | 21 | 13 | 9 | 29 | 27 |

## Files

- `branch_summary.csv`: one row for each case × recipient × factor, with original 560-action winner and local 24-action winner kept separate.
- `per_action.csv`: all 24 steps, including right-donor contact, receiver contact, cube/table contact, geometric lift, cube clearance, reward, integration-state hash, and carried/fresh S10 streak counts.
- `control_parity.csv`: exact archived-versus-replayed native/full control checks.
- `input_lock.json`: the hash-pinned 29-case cohort, source fork states, cached commands and saved continuations.
- `run_manifest.json`: artifact hashes, runtime, protocol status and aggregate counts.

## Reproduction

Run the read-only audit/lock step with `python scripts/analysis/run_aloha_component_command_swap.py --preflight`; then run `python scripts/analysis/run_aloha_component_command_swap.py --run`. The run refuses to overwrite a nonempty output directory.
