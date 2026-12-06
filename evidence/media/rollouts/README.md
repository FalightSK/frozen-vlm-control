# Selected rollout videos

These are paired clips from completed evaluations. `manifest.json` records the diagnostic rerun outcomes and file provenance. The GIFs are curated previews from completed replays. The manifests retain source-video provenance.

The four LIBERO previews use seed 3, task 1, and reset 14 for both models. They show agent-camera frames from the verified [failure diagnostic replays](../../../docs/analysis/LIBERO.md). Both prompts request the bowl on the stove. The original reaches it at action 89 for GR00T and 85 for Qwen. The rewrite reaches the bowl-on-cabinet predicate at action 278 for GR00T and 250 for Qwen. The previews stop at the corresponding event or the first captured frame after it.

| ALOHA matched start | GR00T | Qwen |
|---|---|---|
| 10097 | ![GR00T success](aloha_seed3_groot_start10097.gif) | ![Qwen failure](aloha_seed3_qwen3vl_start10097.gif) |
| 10086 | ![GR00T failure](aloha_seed3_groot_start10086.gif) | ![Qwen success](aloha_seed3_qwen3vl_start10086.gif) |
