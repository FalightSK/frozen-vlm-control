# frozen-vlm-control

Do frozen features from robot-adapted **GR00T N1.7** help a newly trained action policy compared with stock-lineage **Qwen3-VL-2B**? We compare frozen layer-16 features using the same head architecture within each benchmark and three independent training seeds.

| Benchmark | GR00T | Qwen | Main finding |
|---|---:|---:|---|
| ALOHA Transfer Cube | **52.2%** | **28.7%** | GR00T leads at sustained pickup. With equal time after pickup, the policies finish at nearly the same rate. |
| LIBERO-Goal | **89.8%** | **89.8%** | Canonical scores are comparable. Both policies lose many successes under the tested rewrites. |

## ALOHA: where the transfer gap starts

At a separate 560-action cap, starts with only one sustained pickup accounted for **82 of GR00T's 99 extra transfers**. On the 220 matched starts where both policies achieved sustained pickup and had the same time to finish, GR00T succeeded **194** times and Qwen **195** times. Swapping eight commands changed pickup outcomes on selected starts. A targeted visual feature patch matched the background control in total pickups, leaving the feature mechanism open. [ALOHA analysis](docs/analysis/ALOHA.md)

## LIBERO: does the wording matter?

We reworded the instructions for **all ten goals** while holding each goal and start fixed. With the additional rewrites, success fell from **58/60 to 26/60** for GR00T and from **57/60 to 24/60** for Qwen. On selected replays, both policies followed a different goal under the rewrite. [LIBERO analysis and plot](docs/analysis/LIBERO.md)

## Explore or reproduce

- [Benchmark details, seed-level results, and offline loss](docs/RESULTS.md)
- [Supporting tables, figures, and provenance](docs/analysis/README.md)
- [Commands and environment guide](scripts/README.md)
- [Matched rollout previews](evidence/media/rollouts/README.md)

The endpoint comparison includes an intermediate model in the lineage, so it cannot isolate a single pretraining stage. The two simulators differ in embodiment, observations, and actions.

## Publication

Accepted at [iSAI-NLP 2026](https://isai-nlp2026.aiat.or.th/). The [accepted manuscript](manuscript/main.pdf) and [oral deck](Action-Omni-Oral_Presentation.pptx) are previous-version snapshots. The follow-up analyses above are maintained in the repository.
