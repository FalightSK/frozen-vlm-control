# Selected rollout videos

These are paired clips from completed evaluations. `manifest.json` records the diagnostic rerun outcomes and file provenance. The GIFs are curated previews from completed replays. The manifests retain source-video provenance.

The four LIBERO previews use seed 4, task 1, and reset 14 for both models. Both prompts request the bowl on the stove. The original reaches it at action 88 for GR00T and 82 for Qwen. The exact rewrite reaches the stove at action 265 for GR00T. Qwen reaches the bowl-on-cabinet predicate at action 287 and misses the stove goal by action 400. The clips show the agent camera through the corresponding event or the first captured frame after it.

Reproduce these verified replays with `python scripts/analysis/diagnose_libero_paraphrase_failures.py --seed 4 --start 14 --tasks 1 --output tmp/libero_readme_replays`. This case is separate from the seed-3 [failure diagnostic](../../../docs/analysis/LIBERO.md).

| ALOHA matched start | GR00T | Qwen |
|---|---|---|
| 10097 | ![GR00T success](aloha_seed3_groot_start10097.gif) | ![Qwen failure](aloha_seed3_qwen3vl_start10097.gif) |
| 10086 | ![GR00T failure](aloha_seed3_groot_start10086.gif) | ![Qwen success](aloha_seed3_qwen3vl_start10086.gif) |
