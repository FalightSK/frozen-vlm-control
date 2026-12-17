# frozen-vlm-control

Do frozen features from robot-adapted **GR00T N1.7** help a newly trained action policy compared with stock-lineage **Qwen3-VL-2B**? We compare frozen layer-16 features using the same head architecture within each benchmark and three independent training seeds.

| Benchmark | GR00T | Qwen | Main finding |
|---|---:|---:|---|
| ALOHA Transfer Cube | **52.2%** | **28.7%** | GR00T leads at sustained pickup. With equal time after pickup, the policies finish at nearly the same rate. |
| LIBERO-Goal | **89.8%** | **89.8%** | Canonical scores are comparable. Both policies lose many successes under the tested rewrites. |

## ALOHA: where the transfer gap starts

At a separate 560-action cap, starts with only one sustained pickup accounted for **82 of GR00T's 99 extra transfers**. Swapping eight commands changed pickup outcomes on selected starts. A targeted visual feature patch matched the background control in total pickups, leaving the feature mechanism open. [ALOHA analysis](docs/analysis/ALOHA.md)

| ALOHA matched start, seed 3 | GR00T | Qwen |
|---|---|---|
| 10097 | **Transfer success**<br>![GR00T transfers the cube](evidence/media/rollouts/aloha_seed3_groot_start10097.gif) | **Transfer failure**<br>![Qwen misses the transfer](evidence/media/rollouts/aloha_seed3_qwen3vl_start10097.gif) |
| 10086 | **Transfer failure**<br>![GR00T misses the transfer](evidence/media/rollouts/aloha_seed3_groot_start10086.gif) | **Transfer success**<br>![Qwen transfers the cube](evidence/media/rollouts/aloha_seed3_qwen3vl_start10086.gif) |

These two archived starts illustrate opposite benchmark outcomes. [Command-swap replay](evidence/aloha/sustained_pickup/command_swap/example_clips/s3_start10078_gr00t_Qwen_four_branches.gif)

### Equal time after pickup

Both rows count completed transfers on the same 220 matched cases where both policies sustained pickup.

| Time budget | GR00T | Qwen | GR00T − Qwen |
|---|---:|---:|---:|
| Original deadline of 400 actions from reset | 180/220 | 142/220 | +38 |
| 160 actions for each policy after its own pickup | **194/220** | **195/220** | −1 |

### Starting position and pickup

![Training demo counts and the matched pickup gap by starting cube position](evidence/aloha/pickup_position/training_and_pickup_heatmap.png)

The left map counts estimated training demos in each square. The right map compares the policies on identical test starts. **Blue** favors GR00T, **orange** favors Qwen, **white** is a tie, and **gray** has no trials. A label of `+6 / 12` means GR00T made six more sustained pickups out of 12 matched trials. Darker colors indicate a larger gap relative to the number of trials.

## LIBERO: does the wording matter?

We reworded the instructions for **all ten goals** while holding each goal and start fixed. With the additional rewrites, success fell from **58/60 to 26/60** for GR00T and from **57/60 to 24/60** for Qwen. On selected replays, both policies followed a different goal under the rewrite. [LIBERO analysis and plot](docs/analysis/LIBERO.md)

| LIBERO plate-to-stove-front, seed 3, reset 14 | GR00T | Qwen |
|---|---|---|
| **Original**<br>“push the plate to the front of the stove” | ![GR00T pushes the plate with the original instruction](evidence/media/rollouts/libero_plate_stove_gr00t_canonical.gif) | ![Qwen pushes the plate with the original instruction](evidence/media/rollouts/libero_plate_stove_qwen_canonical.gif) |
| **Rewrite**<br>“Move the plate to the stove's front by pushing it.” | ![GR00T pushes the plate with the rewritten instruction](evidence/media/rollouts/libero_plate_stove_gr00t_paraphrase.gif) | ![Qwen pushes the plate with the rewritten instruction](evidence/media/rollouts/libero_plate_stove_qwen_paraphrase.gif) |

The clips show one matched reset where both policies succeeded under both wordings. Across the six trials per policy with this exact rewrite, both succeeded five times. The aggregate results above include all ten goals and show a similar overall drop for the two policies.

<details>
<summary>Show paired wording results across all ten goals</summary>

![Matched successes gained and lost under the two wording sets](evidence/libero/paraphrases/strong/task_transitions.png)

</details>

## ALOHA training-loss follow-up

At seed 3 and epoch 250, LeRobot-style masked L1 raised GR00T from **49.5% to 63.0%** and Qwen from **34.5% to 36.5%** on 200 matched held-out starts per backbone. A separate native evaluation of released ACT checkpoints recovered LeRobot's published advantage over original ACT on LeRobot's own 500 starts. [Methods, matched results, and reproduction details](docs/analysis/ALOHA.md#loss-follow-up)

## Explore or reproduce

- [Benchmark details, seed-level results, and offline loss](docs/RESULTS.md)
- [Supporting tables, figures, and provenance](docs/analysis/README.md)
- [Commands and environment guide](scripts/README.md)
- [Matched rollout previews](evidence/media/rollouts/README.md)

The endpoint comparison includes an intermediate model in the lineage, so it cannot isolate a single pretraining stage. The two simulators differ in embodiment, observations, and actions.

## Publication

Accepted at [iSAI-NLP 2026](https://isai-nlp2026.aiat.or.th/). The [accepted manuscript](https://github.com/FalightSK/frozen-vlm-control/blob/fad002d200b86a2a2b5f8afc37a2ee017e467d9b/manuscript/main.pdf) and [oral deck](Action-Omni-Oral_Presentation.pptx) document the conference study. The [updated manuscript](manuscript/main.pdf) includes the subsequent experiments.
