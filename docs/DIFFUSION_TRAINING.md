# Earlier image-training diagnostics

The following records describe the earlier pilot and matched-derivative experiments. For the 512px image results in Figures 3 and 4 and Appendix A of the December 6 manuscript, use the [GPU training guide](IMAGE_REPRODUCTION.md) and [saved measurements](../experiments/diffusion_training/results/diffusion-512/README.md).

| Finding | Saved evidence |
| --- | --- |
| 962 of 1,000 early updates clipped; component-gradient ratios | `paper/evidence/diagnostics/early_training_audit.json` |
| Production local geometry, 64 anchors, variable target counts | `paper/evidence/diagnostics/production_geometry.json` |
| Full-ten versus final-two-step derivatives on eight images/four prompts | `paper/evidence/diagnostics/matched_vjp_records.json`, `matched_vjp_summary.json` |
| Latent FP64 finite differences | `paper/evidence/diagnostics/precision_records.json` |
| Resize backward repeatability | `paper/evidence/diagnostics/resize_records.json` |

`python paper/python/verify_reported_diagnostics.py` checks the reported numeric
claims from these saved records. It performs no model execution.

The 512px acquisition code is
`python -m experiments.spot512.gpu512_matched_vjp --cache /path/to/cache
--geometry /path/to/four-prompt-geometry.pt --output /path/to/new/results`.
Run it on a GPU VM with the original recorded caches, conditioning and initial
parameters; they are not included in Git. The minimal frozen runtime is retained
under `experiments/spot512/runtime/`. The original image-training diagnostics
also remain recoverable using the source inventory; exact earlier runs depend
on their documented source versions and external model banks.

The core pipeline and numerical regression tests remain under `distillation/`
and `tests/`. Tests use small/random models and do not establish image quality.
