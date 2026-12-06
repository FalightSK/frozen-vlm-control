# ALOHA equal post-S10 action budget

## Question
Does the ALOHA GR00T-versus-Qwen result persist when both policies receive the same 160 actions (3.2 seconds at 20 ms/action) after the verified S10 pickup confirmation?

## Protocol
The cohort is the 220 matched reset starts where both saved policies previously attained S10: 69, 59, and 92 pairs for training seeds 3, 4, and 5. We rerun each path from its original reset with its locked epoch-250 checkpoint and recorded policy-sampling seed. The same live policy and simulator state run continuously through the longer of the archived horizon and S10+160. Every archived action, robot state, reward, reset state, and reset image is checked before an extension is accepted.

R4 is the simulator's official success event. R4 by action S10+160 counts as success in the fixed window. A no-R4 outcome requires the full 160 post-S10 actions. If a non-R4 path cannot be observed for all 160 actions, it is censored and is not labeled a fixed-window failure. Archived baseline R4 is retained separately: a baseline R4 after S10+160 is not counted as equal-window success, although continuous replay continues through it to verify the full saved prefix.

## Results
Paired outcomes: both R4 177; GR00T only 17; Qwen only 18; neither 8; censored pairs 0.
Archived baseline R4 counts reconcile to GR00T 180/220 and Qwen 142/220. Fixed-window R4 counts are GR00T 194/220 and Qwen 195/220; replay-unverified pairs are reported separately (0).

| Seed | n | Baseline GR-only | Baseline Qwen-only | Equal-window GR-only | Equal-window Qwen-only | Equal-window both | Equal-window neither | Censored | Unverified |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 69 | 10 | 6 | 3 | 5 | 60 | 1 | 0 | 0 |
| 4 | 59 | 16 | 3 | 5 | 4 | 46 | 4 | 0 | 0 |
| 5 | 92 | 26 | 5 | 9 | 9 | 71 | 3 | 0 | 0 |

![Paired outcomes by training seed](equal_window_pair_outcomes.png)

![Cumulative R4 by elapsed time](r4_by_post_s10_time.png)

### Baseline-to-equal-window changes
See `gain_loss_new_r4_by_seed.csv`. ‘Baseline success after window’ is an archived R4 that occurred after the shared 160-action budget. ‘New R4’ means the archived policy did not reach R4 in its original 400-action episode, but the same uninterrupted replay reaches R4 by S10+160 after extension. This is a descriptive change for the same trained policy and reset.

## Limits
This conditions on both policies already attaining S10, so it addresses post-pickup behavior and does not estimate full-cohort success. The 220 reset pairs are clustered under only three training seeds; they are not 220 independent trained policies. The analysis compares an equal action budget, not equal wall-clock computation or matched internal policy replans. It makes no causal claim about why one backbone differs and makes no post-R4 retention claim.

## Reproduction
Use the existing `vla` Python 3.12/Torch environment and local model/cache assets. The current machine has Transformers 5.3 there, so the wrapper loads the already installed pure-Python Transformers 4.57.6 and Hub 0.36 source from `vla_libero`; all compiled packages stay native to `vla`. No packages are installed or environment changed. First run the horizon-extension smoke, then the 220 matched pairs:

```powershell
C:\Users\SK\miniconda3\envs\vla\python.exe scripts/analysis/run_aloha_equal_pickup_time_overlay.py --mode smoke
C:\Users\SK\miniconda3\envs\vla\python.exe scripts/analysis/run_aloha_equal_pickup_time_overlay.py --mode all
```

`--mode all` resumes completed per-path JSON records under ignored `asset/durable/aloha/equal_pickup_time/`; it refuses changed inputs and reports failed/censored records instead of replacing them. `--retry-failed` preserves old failed attempts under a timestamped filename before retrying.

## Provenance
`cohort_lock.json` hashes the cohort source, final-test results, trajectories, checkpoints, replay-validation table, inference/simulator source files, and Gym-Aloha package assets. `manifest.json` records the exact Python/Torch/Transformers/Hub/MuJoCo/GPU runtime, both package source origins, and hashes of the analysis scripts, tracked outputs, and resumable path records.
