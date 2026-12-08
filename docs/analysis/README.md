# Analysis

- [ALOHA pickup](ALOHA.md) covers the extended deadline, equal-time handover, command swaps, the visual feature intervention, the seed-3 loss follow-up, and the released ACT reproduction.
- [LIBERO language](LIBERO.md) covers all ten goals, two wording sets, and selected failure replays.
- [Benchmark results](../RESULTS.md) lists the final scores and the offline loss finding.
- [Benchmark audit](provenance/progression_integrity_audit.json) · [paired seed data](../../evidence/benchmark/stage1_results.json) · [offline loss and rollout anchors](../../evidence/benchmark/checkpoint_anchor_alignment.csv)

The `evidence/` directory holds the tables, figures, prompts, and manifests. The [previous analysis tree](https://github.com/FalightSK/frozen-vlm-control/tree/081f782/evidence) preserves the original Markdown reports referenced by saved manifests. Full simulator replay requires the local inputs listed by the scripts and manifests.

The five original analysis stages share one [benchmark evidence folder](../../evidence/benchmark/). It retains the seed comparison, rollout breakdowns, instruction swaps, action probes, and checkpoint alignment under their original filenames.
