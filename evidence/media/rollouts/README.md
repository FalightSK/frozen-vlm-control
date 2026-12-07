# Selected rollout videos

These are paired clips from completed evaluations. `manifest.json` records the diagnostic rerun outcomes and file provenance. The GIFs are curated previews from completed replays. The manifests retain source-video provenance.

The four LIBERO previews use seed 3, task 5, and reset 14 for both models. Both prompts request pushing the plate to the front of the stove. The original instruction reaches the official goal at action 118 for GR00T and 123 for Qwen. The exact rewrite reaches it at actions 215 and 336, respectively. The clips show the agent camera through the official goal event.

Reproduce these verified replays with `python scripts/analysis/diagnose_libero_paraphrase_failures.py --seed 3 --start 14 --tasks 5 --output tmp/libero_readme_replays`. This success example is separate from the [selected failure diagnostic](../../../docs/analysis/LIBERO.md).

| ALOHA matched start | GR00T | Qwen |
|---|---|---|
| 10097 | ![GR00T success](aloha_seed3_groot_start10097.gif) | ![Qwen failure](aloha_seed3_qwen3vl_start10097.gif) |
| 10086 | ![GR00T failure](aloha_seed3_groot_start10086.gif) | ![Qwen success](aloha_seed3_qwen3vl_start10086.gif) |
