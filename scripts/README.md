# Commands

Run these commands from the repository root. Use the existing `vla` environment for ALOHA and `vla_libero` for LIBERO.

## Read or reproduce the results

| Task | Where to start |
|---|---|
| Read the benchmark and follow-up findings | [Results](../docs/RESULTS.md) |
| Find ALOHA pickup and LIBERO wording evidence | [Evidence index](../docs/analysis/README.md) |
| Regenerate the LIBERO wording summary from saved records | `python scripts/analysis/summarize_libero_strong_paraphrases.py` |
| Check the code with synthetic inputs | `python -B -m unittest discover -s tests -q` |

The evidence reports list the exact commands and saved inputs needed for simulator reproduction. See the [local asset layout](../docs/ASSET_LAYOUT.md) for datasets, checkpoints, and durable records.

## Run the experiment pipeline

| Entrypoint | Purpose |
|---|---|
| [prepare_protocol.py](prepare_protocol.py) | Create episode splits and training-only statistics. |
| [precompute.py](precompute.py) | Cache frozen features. |
| [train.py](train.py) | Train one action head. |
| [evaluate.py](evaluate.py) / [eval_libero.py](eval_libero.py) | Run closed-loop evaluation. |
| [run_experiment.py](run_experiment.py) | Train or resume one seed with its locked protocol. |

Use `--help` to inspect arguments. The [original ALOHA plan](../evidence/benchmark/aloha_progression_plan.json) and [original LIBERO plan](../evidence/benchmark/libero_progression_plan.json) are preserved as benchmark provenance. Use the local Python entrypoints above for new work.

## Reproduce the seed-3 masked L1 pilot

Use the project ALOHA runtime with CUDA, the pinned layer-16 caches, and the
same frozen snapshots required by the original benchmark. The commands below
use Bash syntax. For GR00T set `exp=exp05`, and for Qwen set `exp=exp06`. Use a
fresh output directory per head. Training performs no simulator rollouts.

```bash
exp=exp05
split=asset/protocols/aloha/97fa699cb307366377cec2eb0f29795d967710f9ffe0fea9d1e1c50108b8d537.json
out=asset/runs/aloha_masked_l1_seed3/$exp

python scripts/train.py --dataset aloha --exp "$exp" --seed 3 \
  --cache "asset/cache/precomputed/aloha/$exp/vlm_embeddings.h5" \
  --split-manifest "$split" --output-dir "$out" \
  --batch-size 128 --steps-per-epoch 140 --epochs 250 --min-epochs 250 \
  --max-steps 35000 --warmup-steps 5376 --lr-decay-steps 53760 \
  --probe-epochs 250 --checkpoint-every-steps 2000 --workers 1 --lerobot-style-l1

python scripts/evaluate.py --dataset aloha --exp "$exp" \
  --checkpoint "$out/checkpoints/probe_step_00035000.pt" \
  --episodes 200 --seed-offset 10000 --render-samples 0 --no-video \
  --output "$out/heldout.json"
```

The evaluator loads the 400-action cap from the checkpoint. For the separate
epoch-50 pilot, use 50 for both epoch arguments, 7,000 updates, and probe epochs
25 and 50. Evaluate `probe_step_00007000.pt` on 50 development starts at offset
20000. Use `--mask-padded-action-loss` in place of `--lerobot-style-l1` to reproduce
the masked MSE pilot. Keep the same warmup and cosine schedule.

[Archived outcomes and provenance](../evidence/aloha/loss_followup/)
