# Conference manuscript

[Read the revised paper](main.pdf) · [LaTeX source](main.tex) · [Experiment records](../docs/RESULTS.md)

The current iSAI-NLP manuscript includes the extended ALOHA deadlines, sustained pickup and handoff analysis, LIBERO wording tests, feature and command interventions, and the seed-3 training objective pilot. The oral deck reflects the earlier presentation.

From the repository root, run `python manuscript/plot_followups.py` to regenerate the paired pickup and timing figure, LIBERO wording counts, and deadline curves from the archived CSV and JSON records in `evidence/`. The training progression panel uses the column layout from `scripts/analysis/plot_manuscript_column_figures.py`. The four PDF figures are included in `figures/`.

Build with `tectonic manuscript/main.tex` using IEEEtran and Times New Roman. The source checks the six-page limit.
