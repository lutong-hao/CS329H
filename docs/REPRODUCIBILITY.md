# Reproducing the submission

Run commands from the repository root. A CPU environment suffices for saved-data
analysis and the regression suite; encoder extraction and image generation need
the model dependencies and suitable hardware.

| Paper component | Implementation | Inputs and evidence |
| --- | --- | --- |
| Synthetic OT / DPO trade-off | `synthetic/run.py`, `synthetic/overnight.py`, `synthetic/dpo.py`; analysis in `scripts/report_final_synthetic.py` | `configs/dense64.json`; `paper/evidence/synthetic_plot_means.json` |
| Style-count / reward-rank controls | `synthetic/style_reward_rank.py`, `synthetic/metric_penalty_ablation.py` | Corresponding `configs/*64.json`; original OT results in `paper/evidence/dpo_ablation/` |
| Matched DPO addition | `synthetic/dpo_style_ablation.py`, `scripts/analyze_dpo_style_ablation.py` | `configs/dpo_style_ablation64_20261205.json`; 608 verified saved endpoints in `paper/evidence/dpo_ablation/` |
| Repeated prompt-group cross-validation | `preference/repeat_subspace_linear_heads.py`, `preference/train_subspace_linear_heads.py` | 3 repeats, 5 outer folds; `paper/evidence/linear_heads_repeated.json`, saved margins and prompt metrics |
| Reward-gradient coverage and controls | `preference/analyze_pickscore_subspace.py`, `preference/analyze_revision_controls.py`, `preference/clean_subspace_coverage.py` | `paper/evidence/coverage_prompt_clean.json`, `revision_controls.json`, and compact plot inputs |
| Natural-language concept directions | `preference/semantic_geometry.py`, `preference/analyze_subspace_interpretability.py`, `preference/bootstrap_concept_alignment.py` | `preference/semantic_concepts_expanded.json`; `paper/evidence/concept_alignment_bootstrap.json` |
| Concept overlap and orthogonal span | `paper/analyze_concept_basis.py` | Self-contained `paper/evidence/concept_basis_inputs.npz` |
| Diffusion optimization and numerical diagnostics | `distillation/diagnostic_suite.py`, `distillation/probe.py`; historical measured controls below | [Training guide](DIFFUSION_TRAINING.md), paper diagnostic evidence |
| Controlled 512px run | `experiments/spot512/` | [Full protocol](../experiments/spot512/README.md), [committed results](../results/spot512-2026-12-04/README.md) |

## Data boundaries

The paper folder includes sufficient compact inputs to regenerate its current
figures. Refitting reward heads and bases requires the original pooled features,
human comparisons, text embeddings, and prompt-group assignments under
`output/preference/semantic-expanded/`. The training scripts record their splits,
seeds, settings, and source hashes. Large model weights, original image banks,
and optimizer checkpoints are not Git assets.

`preference/requirements.txt` records the fuller reward-training environment.
Historical launchers may require extra services or machine-specific data paths;
they are retained as source provenance rather than submission entry points.

## Historical controls and original run scripts

The source-preservation commit is
`ff11ae68fe88e95aed338d339bf09f03c84ab0ca`. All retained source versions are
indexed in `reproducibility/source_manifest.json`, including the original GPU
gradient/adjoint controls, training investigations, and cloud run scripts.

For example, recover the original diagnostic sources into a separate directory:

```bash
python scripts/source_inventory.py restore \
  --prefix output/gpu-diagnostics-20261203/ --output restored-sources
```

This restores source files only, with their original relative paths; the input
artifacts and original environment still need to be supplied. It does not run
the recovered scripts. [Inventory documentation](../reproducibility/README.md)
explains exclusions and verification.
