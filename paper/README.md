# Paper analysis and figures

This directory contains the December 5 report source, figures, and compact
evidence. [analysis_preview.pdf](analysis_preview.pdf) is the complete Results
excerpt; [report_revised.tex](report_revised.tex) is the integrated report source.
[methods_audit.txt](methods_audit.txt) and [plot_provenance.txt](plot_provenance.txt)
record the scientific scope and interpretation limits.

## Reproduce the current figures

From the repository root, install `requirements-analysis.txt`, then:

```bash
python paper/analyze_concept_basis.py
python paper/center_plot_intervals.py
python paper/build_linear_visuals.py
python paper/build_repeated_visuals.py
python paper/build_dpo_visuals.py
python paper/build_concept_basis_visuals.py
python paper/merge_support.py
```

Run these in order: the repeated-curve builder writes the first three supporting
pages, and the final merge appends the DPO and concept-span pages. Outputs are
written within this directory. None of these commands trains models, downloads
weights, or requires the original image/embedding caches. For cache extraction,
the two numerical analysis scripts also provide optional `--prepare-*` flags;
those require the original project data layout.

The LaTeX previews can be compiled from this directory with an installed TeX
distribution: `pdflatex analysis_preview.tex` and
`pdflatex requested_sections.tex`. The bundled preview style is NeurIPS 2025;
the full original report's template and bibliography remain external where
referenced in its source.

## Evidence and source

- `evidence/`: saved predictions, prompt-level metrics, fitted bases, bootstrap
  summaries, compact DPO endpoints, provenance, and validation records.
- `plots/` and `examples/`: generated figures and selected unchanged images.
- [plot_provenance.txt](plot_provenance.txt): exact data-to-figure definitions.
- [methods_audit.txt](methods_audit.txt): completed analyses and proposed analyses
  that were not performed.
- [../preference/](../preference/): canonical subspace and semantic analysis code.
- [../synthetic/](../synthetic/): canonical synthetic training and ablation code.

Older report builders and duplicated research-code exports are recoverable via
[the source inventory](../reproducibility/README.md). `submission_manifest.json` describes the files actually included here.
The repeated-CV fold predictions and prompt-level metrics are retained. The
superseded single-split parameter archive and earlier figures remain in Git
history; the small single-split summaries remain for the methods audit.
