# Analysis evidence

The [benchmark results](../RESULTS.md) distinguish the original tests, the ALOHA horizon follow-up, and the LIBERO wording challenge. Related assets listed here are curated evidence. Raw tensors, checkpoints, simulation traces, and temporary outputs are external to the public source tree.

Full simulator reproduction also requires the original local evidence archive. Restore the source paths listed in the replay scripts and their manifests before running them. The published tables do not contain the simulator snapshots, saved policy chunks, or raw images required for replay.

## ALOHA

- [Extended horizon and pickup accounting](../../evidence/aloha/full_horizon_560/remaining_gap_audit_v1/report.md) quantifies where the official transfer gap remains at 560 actions.
- [Equal time after sustained pickup](../../evidence/aloha/equal_pickup_time/report.md) compares handover after a common 160-action window.
- [Command swap analysis](../../evidence/aloha/sustained_pickup/command_swap/analysis_v1/report.md) separates the arm and gripper interventions on selected forks.
- [Contact-frame feature patch](../../evidence/aloha/sustained_pickup/temporal_feature_patch.md) records the offline response and the simulator replay against a background control.

## LIBERO

- [Ten-task instruction rewording](../../evidence/libero/paraphrases/strong/report.md) shows paired success changes for the earlier and additional rewrites.
- [Exact prompts and selected failure replay](../../evidence/libero/paraphrases/README.md) documents the test cases, reproducibility commands, and examples of alternate-goal completion.
- [Benchmark task counts](stage2/libero_task_seed_counts.csv) cover all ten familiar goals under their canonical instructions.

## Benchmark validation

- [Final checkpoint and evaluation integrity](provenance/progression_integrity_audit.json)
- [Paired seeds and reset cohorts](stage1/stage1_results.json)
- [Offline loss and development rollout anchors](stage5/checkpoint_anchor_alignment.csv)
