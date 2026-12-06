# Selected rollout videos

These are paired clips from completed evaluations. `manifest.json` records the diagnostic rerun outcomes and file provenance. The GIFs are curated previews from completed replays. The manifests retain source-video provenance.

The [LIBERO wording comparison](libero_bowl_to_stove_rewrite.gif) uses GR00T seed 3, task 1, reset 14. It combines the agent-camera frames from the verified original and rewritten [failure diagnostic replays](../../../docs/analysis/LIBERO.md). Both prompts request the bowl on the stove. The original reaches it at action 89, and the rewritten rollout reaches the bowl-on-cabinet predicate at action 278. The preview freezes the original at success and ends the rewrite at the first displayed frame after cabinet placement.

| ALOHA matched start | GR00T | Qwen |
|---|---|---|
| 10097 | ![GR00T success](aloha_seed3_groot_start10097.gif) | ![Qwen failure](aloha_seed3_qwen3vl_start10097.gif) |
| 10086 | ![GR00T failure](aloha_seed3_groot_start10086.gif) | ![Qwen success](aloha_seed3_qwen3vl_start10086.gif) |
