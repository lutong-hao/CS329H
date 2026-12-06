# SPOT-Diffusion

Code and measured evidence used in the CS329H report, **Project (20)**, on
`pickscore-distillation`. [paper/current_report.pdf](paper/current_report.pdf)
preserves the uploaded manuscript unchanged.

| Report section | Implementation and evidence |
| --- | --- |
| 4.1 Preference judges | [preference/](preference/README.md), [measurements](paper/evidence/reward_models/) |
| 4.2 Synthetic experiments | [synthetic/](synthetic/README.md), [configurations](configs/), [DPO endpoints](paper/evidence/dpo_ablation/) |
| 4.3 Subspaces and semantic directions | [preference/](preference/README.md), [paper analyses](paper/README.md) |
| 4.4 Diffusion training diagnostics | [diagnostic guide](docs/DIFFUSION_TRAINING.md), [measurements](paper/evidence/diagnostics/) |

## Reproduce the three figures

Use Python 3.10+ in a virtual environment:

```bash
python -m pip install -r requirements-analysis.txt
python paper/python/reproduce_figures.py
```

This reads bundled numerical observations and nine selected image examples.
It performs no training, inference, downloads, or cloud operations. See
[paper/README.md](paper/README.md) for PNGs, plotting code, exact points, and
Overleaf inserts.

## Research code

[The reproduction map](docs/REPRODUCIBILITY.md) distinguishes saved-data analysis
from training and identifies external inputs. For numerical tests, install
`requirements.txt` and `requirements-dev.txt`, then run `python -m pytest`.
`requirements.txt` includes the diffusion dependencies needed by the tiny-model
integration tests. Run the separate CLIP package tests from `reward_model/`.

Shared implementation dependencies remain, even if a module also contains older
entry points. Superseded figures, unused analyses, cloud wrappers, and image-
diffusion performance experiments absent from the current PDF were removed from
the working tree. They remain in Git history; see [reproducibility/](reproducibility/README.md).

The PDF is a draft. [Review notes](paper/review_notes.txt) identify its current
citation, scope, caption, and mathematical issues. No manuscript result or prose
was silently changed during this cleanup.

Original frozen CLIP judge training and tests: [reward_model/](reward_model/README.md).
