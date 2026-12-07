# Preference models and semantic geometry

This directory retains training and analysis used in the judge comparison and subspace experiments,
including their shared dependencies. [The reproduction map](../docs/REPRODUCIBILITY.md)
links reported claims to code and saved evidence.

- SigLIP training: `attention_large.py`, `train_large_frozen.py`,
  `train_large_lora.py`, `train_frozen_sweep.py`, `regularization_phase.py`.
- Subspaces: `analyze_pickscore_subspace.py`, `analyze_revision_controls.py`,
  `clean_subspace_coverage.py`, `run_hpdv3_geometry.py`.
- Human preference heads: `train_subspace_linear_heads.py`,
  `repeat_subspace_linear_heads.py` (nested prompt-group cross-validation).
- Named probes: `semantic_concepts_expanded.json`, `semantic_geometry.py`,
  `analyze_subspace_interpretability.py`, `bootstrap_concept_alignment.py`.
- Figure 6 evaluation on a VM: `compute_concept_responses.py`.

Training, encoder extraction, and refitting require original manifests, model
revisions, feature caches, and comparison labels. Supply data paths through each
script's CLI; historical defaults describe the original run layout. A missing
cache is not replaced with synthetic observations.

For reproducing the actual paper figures, use the saved-data commands in
[paper/README.md](../paper/README.md). Unused plotting alternatives, benchmark
entry points, and cloud launch wrappers were removed from the working tree.

Original frozen CLIP judge training and tests: [reward_model/](../reward_model/README.md).
