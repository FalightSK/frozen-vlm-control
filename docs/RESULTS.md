# frozen-vlm-control results

We test whether frozen features from the robot-adapted GR00T N1.7 endpoint help a newly trained action policy compared with stock-lineage Qwen3-VL-2B features. The intermediate Cosmos-Reason2 endpoint prevents attribution to a single pretraining stage. ALOHA and LIBERO differ in embodiment, action space, cameras, and instruction design, so their comparison cannot isolate any one of those factors. [Comparison and validity notes](../evidence/validation/comparison.md)

## Locked benchmark

Both backbones expose frozen language layer 16 features. The action-head architecture is matched within each benchmark. Seeds 3, 4, and 5 independently train each backbone's head.

| Benchmark | Checkpoint | Starts per policy | GR00T seeds 3 / 4 / 5 | Qwen seeds 3 / 4 / 5 |
|---|---|---:|---|---|
| ALOHA Transfer Cube | Epoch 250 | 200 | 49.5 / 42.5 / 64.5% | 34.5 / 18.0 / 33.5% |
| LIBERO-Goal | Epoch 120 | 400 | 89.0 / 88.8 / 91.8% | 89.8 / 91.8 / 88.0% |

GR00T leads in all three ALOHA seed pairs, with means of 52.2% and 28.7%. LIBERO means are both 89.8%, with mixed seed directions. The independent training replicates are the trained heads. Paired resets measure variation conditional on those heads. Equal means do not establish equivalence. [Benchmark data](../evidence/benchmark/stage1_results.json) · [Integrity audit](analysis/provenance/progression_integrity_audit.json)

## ALOHA pickup

At the separate 560-action cap, GR00T completed 376 transfers and Qwen completed 277. Starts where only one policy sustained pickup account for 82 of the net 99 difference. Sustained pickup means ten consecutive off-table steps with the designated donor-finger contact. When both policies sustained pickup and received 160 actions afterward, they finished 194/220 and 195/220 transfers, respectively. [ALOHA pickup analysis](analysis/ALOHA.md)

On 29 selected local pickup disagreements, replacing the first eight executed commands transferred the pickup outcome in both directions. A later intervention copied cube-and-gripper visual feature vectors from first contact into the pre-contact features. Command predictions changed, but replaying them yielded the same total pickups as the background patch within each policy. The tested feature patch did not isolate the source of GR00T's advantage.

## LIBERO instruction wording

| Policy | Canonical wording | Earlier near rewrite | Additional rewrite |
|---|---:|---:|---:|
| GR00T | 58/60 | 55/60 | 26/60 |
| Qwen | 57/60 | 53/60 | 24/60 |

The wording test repeats two held-out starts per task across the three trained seeds for all ten tasks. Both policies lost success in every seed with the additional rewrites. On a selected bowl-to-stove start, both rewritten instructions changed the first action and both rollouts satisfied the bowl-on-cabinet goal. Two middle-drawer rewrites reached none of the ten official goals. These four replays describe particular failures. The full test measures robustness to the tested formulations. [LIBERO wording and replay analysis](analysis/LIBERO.md)

## Offline validation

Saved anchor validation loss is lowest at epoch 25 for all twelve heads. Later development rollouts often improve after that anchor. The loss curves and rollout comparisons use development checkpoints. [Aligned anchors](../evidence/benchmark/checkpoint_anchor_alignment.csv)

## ALOHA loss and ACT follow-up

At epoch 250 and seed 3, masked L1 increased GR00T by 13.5 percentage points and Qwen by 2.0 points relative to their original MSE heads on 200 matched held-out starts each. The separate native ACT evaluation reproduced the released-checkpoint gap on LeRobot's 500 seeds, at 82.0% versus 67.4% locally. [Loss protocol, paired results, and ACT provenance](analysis/ALOHA.md#loss-follow-up)

## Publication status

The [repository revision](../manuscript/main.pdf) adds the follow-up experiments to the [accepted manuscript](https://github.com/FalightSK/frozen-vlm-control/blob/fad002d200b86a2a2b5f8afc37a2ee017e467d9b/manuscript/main.pdf). The oral presentation reflects the conference version.
