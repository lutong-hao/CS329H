# Current paper and reproducible figures

[current_report.pdf](current_report.pdf) is an unchanged copy of the supplied
`CS329H_Project (20).pdf`. The complete current Overleaf source was not supplied
with this PDF. Superseded manuscript sources remain in Git history. See
[review_notes.txt](review_notes.txt) for the review.

## Three figures, one command

From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python paper/python/reproduce_figures.py
```

| Figure | PNG | Python | Numerical inputs |
| --- | --- | --- | --- |
| 1: synthetic trade-off | [synthetic_tradeoff.png](plots/synthetic_tradeoff.png) | [plot_synthetic.py](python/plot_synthetic.py) | `evidence/synthetic_plot_means.json` |
| 2: sensitivity and accuracy | [sensitivity_accuracy.png](plots/sensitivity_accuracy.png) | [plot_sensitivity_accuracy.py](python/plot_sensitivity_accuracy.py) | `evidence/centered_plot_statistics.json` |
| 3: semantic responses | [nonlinear_with_image_examples_and_bands.png](plots/nonlinear_with_image_examples_and_bands.png) | [plot_semantic_responses.py](python/plot_semantic_responses.py) | `evidence/nonlinear/` and `examples/` |

These are native 300-dpi Matplotlib plots from actual observations. All three
regenerated PNGs were checked pixel-for-pixel against the current draft's assets.
The synthetic display preserves the requested exclusions; all source settings
remain in its JSON. Figure 2 shows ranks 1--256 on logarithmic axes, without
accuracy halos or horizontal reference lines. Its saved data still include the
log-loss and rank-512 results discussed in the text. Figure 3 shows Cartoon style,
Photorealism, and Visual clutter, with Full space, Gradient, PCA, and Random.

The nine JPEG examples are unmodified originals. Their scores, identifiers,
prompts, and hashes are in `evidence/nonlinear/selected_examples.json`. Only the
two clock examples share a prompt. These are not decoded feature steps.

## Verify saved analyses

```bash
python paper/python/verify_semantic_statistics.py
python paper/python/verify_reported_diagnostics.py
python paper/analyze_concept_basis.py
python paper/center_plot_intervals.py
```

The semantic verifier reproduces all 1,212 curve means and half-widths from
saved per-image VM evaluations: 128 anchors, 64 prompt clusters, rank 64, 20
random bases, 2,500 bootstrap draws. Centers are bootstrap means; half-widths
are 1.96 bootstrap standard deviations. These condition on fixed bases, model,
and wording and omit exploratory selection uncertainty. Curvature is from a
frozen normalized-linear reward, not a controlled pixel edit.

The other analyses reproduce the orthogonal concept-span check and the dimension/
alignment summaries, including paired and joint uncertainty. They use bundled
observations without refitting models. `preference/compute_concept_responses.py`
is the optional VM evaluator for Figure 3; pass
`--inputs paper/evidence/nonlinear/feature_inputs.npz --output /path/to/new/run`.
It is separate from plotting and is not run by the reproduction command.

## Overleaf

Upload `plots/` and `figure_inserts/` into the existing NeurIPS project, retain
`\usepackage{graphicx}`, and use each `\input{figure_inserts/figure_...}` block.
The Figure 2 insert corrects its stale three-panel caption without changing the
archived PDF. The synthetic table is `synthetic_ablation_table.tex`.

The 608 DPO endpoint records, repeated-CV fold predictions, and relevant unplotted
analyses remain because they support reported tables and prose. Superseded
supporting PDFs and unused concept/image alternatives are omitted.
