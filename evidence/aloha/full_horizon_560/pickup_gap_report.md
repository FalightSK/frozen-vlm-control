# Where the ALOHA gap remains at action 560

All 600 matched seed–reset comparisons are included. Each physical reset is reused across three independently trained heads per backbone. S10 means ten consecutive donor-contact actions off the table. Handover success is environment reward 4.

| Pickup by 560 | Comparisons | GR00T handovers | Qwen handovers | GR00T lead |
|---|---:|---:|---:|---:|
| Both picked up | 266 | 241 | 224 | +17 |
| Only GR00T picked up | 152 | 135 | 0 | +135 |
| Only Qwen picked up | 81 | 0 | 53 | -53 |
| Neither picked up | 101 | 0 | 0 | +0 |

Groups where exactly one policy picked up contribute a net **+82**; the both-pickup group contributes **+17**. All groups sum to **+99**. This is an accounting of outcomes under the extended deadline.

![Cumulative sustained pickup and handover from reset](pickup_and_handover_timing.png)

## Time remaining after late pickup

A late pickup means first S10 at actions 401–560. Remaining actions are measured at the pickup confirmation. This describes available time; it does not estimate a handover ability with equal post-pickup time.

| Backbone | Actions left | Late pickups | Handover successes |
|---|---:|---:|---:|
| GR00T | 0–39 | 0 | 0 |
| GR00T | 40–79 | 4 | 0 |
| GR00T | 80–119 | 4 | 0 |
| GR00T | 120–159 | 3 | 2 |
| Qwen | 0–39 | 12 | 0 |
| Qwen | 40–79 | 14 | 0 |
| Qwen | 80–119 | 18 | 4 |
| Qwen | 120–159 | 22 | 17 |

On the 266 shared-pickup comparisons, the median paired Qwen-minus-GR00T pickup time is **47 actions**. Shared-pickup comparisons are selected by both policies' outcomes. The cumulative curves have a fixed 600-run denominator and retain all non-events through the deadline.

Reproduce from the repository root using the existing analysis environment:

`python scripts/analysis/analyze_aloha_full_horizon_560.py`

[Per-seed groups](handover_by_pickup_group.csv) · [Paired events](pickup_handover_pairs_560.csv) · [Late pickup timing](late_pickups.csv)
