# frozen-vlm-control

Do frozen features from robot-adapted **GR00T N1.7** help a newly trained action policy compared with stock-lineage **Qwen3-VL-2B**? We compare frozen layer-16 features using the same head architecture within each benchmark and three independent training seeds.

| Benchmark | GR00T | Qwen | Main finding |
|---|---:|---:|---|
| ALOHA Transfer Cube | **52.2%** | **28.7%** | GR00T leads at sustained pickup. With equal time after pickup, the policies finish at nearly the same rate. |
| LIBERO-Goal | **89.8%** | **89.8%** | Canonical scores are comparable. Both policies lose many successes under the tested rewrites. |

## ALOHA: where the transfer gap starts

At a separate 560-action cap, starts with only one sustained pickup accounted for **82 of GR00T's 99 extra transfers**. On the 220 matched starts where both policies achieved sustained pickup and had the same time to finish, GR00T succeeded **194** times and Qwen **195** times. Swapping eight commands changed pickup outcomes on selected starts. A targeted visual feature patch matched the background control in total pickups, leaving the feature mechanism open. [ALOHA analysis](docs/analysis/ALOHA.md)

| ALOHA matched start, seed 3 | GR00T | Qwen |
|---|---|---|
| 10097 | **Transfer success**<br>![GR00T transfers the cube](evidence/media/rollouts/aloha_seed3_groot_start10097.gif) | **Transfer failure**<br>![Qwen misses the transfer](evidence/media/rollouts/aloha_seed3_qwen3vl_start10097.gif) |
| 10086 | **Transfer failure**<br>![GR00T misses the transfer](evidence/media/rollouts/aloha_seed3_groot_start10086.gif) | **Transfer success**<br>![Qwen transfers the cube](evidence/media/rollouts/aloha_seed3_qwen3vl_start10086.gif) |

These two archived starts illustrate opposite benchmark outcomes. [Command-swap replay](evidence/aloha/sustained_pickup/command_swap/example_clips/s3_start10078_gr00t_Qwen_four_branches.gif)

![ALOHA successful transfers before and after equal pickup time on the same 220 matched starts](evidence/aloha/equal_pickup_time/original_vs_equal_time.png)

On the **same 220 matched cases where both policies sustained pickup**, GR00T and Qwen finished 180 and 142 transfers under the original deadline. Giving each policy 160 actions after its own pickup narrowed that difference to 194 versus 195.

![ALOHA heat map of training demo positions and sustained pickup counts for GR00T and Qwen](evidence/aloha/pickup_position/training_and_pickup_heatmap.png)

The left panel maps the 45 estimated training positions. The other panels show sustained pickups / trials in each 3×3 cm cell, using identical starts for the two policies. Trial counts vary across cells. The map shows where the gap appears, while the grid and the estimated demo positions limit conclusions about coverage.

## LIBERO: does the wording matter?

We reworded the instructions for **all ten goals** while holding each goal and start fixed. With the additional rewrites, success fell from **58/60 to 26/60** for GR00T and from **57/60 to 24/60** for Qwen. On selected replays, both policies followed a different goal under the rewrite. [LIBERO analysis and plot](docs/analysis/LIBERO.md)

| LIBERO bowl-to-stove, seed 3, reset 14 | GR00T | Qwen |
|---|---|---|
| **Original**<br>“put the bowl on the stove” | **Bowl on stove**<br>![GR00T puts the bowl on the stove](evidence/media/rollouts/libero_bowl_stove_gr00t_canonical.gif) | **Bowl on stove**<br>![Qwen puts the bowl on the stove](evidence/media/rollouts/libero_bowl_stove_qwen_canonical.gif) |
| **Rewrite**<br>“Move the bowl so it ends up on the stove.” | **Failed the stove goal**<br>![GR00T places the bowl on the cabinet instead of the stove](evidence/media/rollouts/libero_bowl_stove_gr00t_paraphrase.gif) | **Failed the stove goal**<br>![Qwen places the bowl on the cabinet instead of the stove](evidence/media/rollouts/libero_bowl_stove_qwen_paraphrase.gif) |

All four clips are from the **bowl-to-stove task**, with the same starting scene and stove success criterion. In the rewrite row, the bowl lands on the cabinet because both rollouts went to the wrong destination. The clips stop at that observed outcome. Both rewrites failed the requested goal by the 400-action cap.

<details>
<summary>Show paired wording results across all ten goals</summary>

![Matched successes gained and lost under the two wording sets](evidence/libero/paraphrases/strong/task_transitions.png)

</details>

## Explore or reproduce

- [Benchmark details, seed-level results, and offline loss](docs/RESULTS.md)
- [Supporting tables, figures, and provenance](docs/analysis/README.md)
- [Commands and environment guide](scripts/README.md)
- [Matched rollout previews](evidence/media/rollouts/README.md)

The endpoint comparison includes an intermediate model in the lineage, so it cannot isolate a single pretraining stage. The two simulators differ in embodiment, observations, and actions.

## Publication

Accepted at [iSAI-NLP 2026](https://isai-nlp2026.aiat.or.th/). The [accepted manuscript](manuscript/main.pdf) and [oral deck](Action-Omni-Oral_Presentation.pptx) are previous-version snapshots. The follow-up analyses above are maintained in the repository.
