# Paper evidence and plotting code

The [submission guide](../README.md#reproduce-the-figures-and-tables) maps the six December 6 figures and both tables to scripts. This directory contains the inputs for Figures 1, 2, 5 and 6. The image-training package supplies Figures 3 and 4 and Appendix A. The archived December 5 notes, hashes and LaTeX inserts refer to the earlier manuscript, available in the [original team commit](https://github.com/lutong-hao/CS329H/tree/bdbf80d1fd396a69b905a7cdaf690bebc31368cd/paper).

## Synthetic, sensitivity and semantic plots

From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python paper/python/reproduce_figures.py
```

| Figure | PNG | Python | Numerical inputs |
| --- | --- | --- | --- |
| 2 (left) · synthetic trade-off | [synthetic_tradeoff.png](plots/synthetic_tradeoff.png) | [plot_synthetic.py](python/plot_synthetic.py) | `evidence/synthetic_plot_means.json` |
| 5 · sensitivity and accuracy | [sensitivity_accuracy.png](plots/sensitivity_accuracy.png) | [plot_sensitivity_accuracy.py](python/plot_sensitivity_accuracy.py) | `evidence/centered_plot_statistics.json` |
| 6 · semantic responses | [nonlinear_with_image_examples_and_bands.png](plots/nonlinear_with_image_examples_and_bands.png) | [plot_semantic_responses.py](python/plot_semantic_responses.py) | `evidence/nonlinear/` and `examples/` |

These are native 300-dpi Matplotlib plots from actual observations. All three
regenerated PNGs were checked pixel-for-pixel against the December 5 manuscript assets.
The synthetic display preserves the requested exclusions; all source settings
remain in its JSON. The sensitivity plot shows ranks 1--256 on logarithmic axes, without
accuracy halos or horizontal reference lines. Its saved data still include the
log-loss and rank-512 results discussed in the text. The semantic plot shows Cartoon style,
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
is the optional VM evaluator for Figure 6; pass
`--inputs paper/evidence/nonlinear/feature_inputs.npz --output /path/to/new/run`.
It is separate from plotting and is not run by the reproduction command.

## Overleaf

Upload `plots/` and `figure_inserts/` into the existing NeurIPS project, retain
`\usepackage{graphicx}`, and use each `\input{figure_inserts/figure_...}` block.
The original inserts use the December 5 figure numbering. The synthetic table is `synthetic_ablation_table.tex`.

The 608 DPO endpoint records, repeated-CV fold predictions, and relevant unplotted
analyses remain because they support reported tables and prose. Superseded
supporting PDFs and unused concept/image alternatives are omitted.
