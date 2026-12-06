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
