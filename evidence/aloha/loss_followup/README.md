# ALOHA loss follow-up evidence

- `heldout_pairs.csv` contains one matched row per backbone and reset from 10000 to 10199. Success is encoded as 0 or 1. The original MSE rows come from the seed-3 final tests of `aloha_progression_250_v1`.
- `*.eval.json` and `*.train_manifest.json` preserve the epoch-250 masked-L1 rollout records and training configuration. Checkpoint paths inside these raw exports refer to the recording machine. The weights remain local.
- `*.epoch50.eval.json` contains the separate masked-L1 development runs. `masked_mse_epoch50.json` compares the original and masked MSE development runs.
- [Released ACT reproduction](lerobot_act/) uses its own evaluator and reset seeds.

[Analysis and interpretation](../../../docs/analysis/ALOHA.md#loss-follow-up) · [Run commands](../../../scripts/README.md#reproduce-the-seed-3-masked-l1-pilot)
