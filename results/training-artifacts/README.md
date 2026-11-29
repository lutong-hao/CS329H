# Training evidence bundle

This is a **partial local collection**, not a complete training archive. Every subdirectory has a manifest recording source paths, byte counts, SHA-256 hashes, requested artifact availability, and derivation provenance. Original files are copied byte for byte; the source runs are unchanged.

## Available collections

| Collection | Source found locally | Included files |
|---|---|---:|
| [generated-pilot](generated-pilot/manifest.json) | True | 2 |
| [generated-pilot-lr1e-5](generated-pilot-lr1e-5/manifest.json) | False | 0 |
| [generated-pilot-lr1e-5-pres1e-2](generated-pilot-lr1e-5-pres1e-2/manifest.json) | True | 24 |
| [generated-pilot-lr1e-5-pres1e-2-u1000](generated-pilot-lr1e-5-pres1e-2-u1000/manifest.json) | True | 26 |
| [analysis-100-vs-1000](analysis-100-vs-1000/manifest.json) | True | 3 |
| [method-audit](method-audit/manifest.json) | True | 3 |
| [sft](sft/manifest.json) | True | 1 |
| [sft-pickscore-evaluation](sft-pickscore-evaluation/manifest.json) | True | 4 |
| [sft-pickscore-analysis](sft-pickscore-analysis/manifest.json) | True | 4 |

## Reading the evidence

- `summary.json`, `train.jsonl`, `evaluation.jsonl`, saved configs, diagnostics, and previews are original wherever available.
- Missing `summary.md`, `training.csv`, and `metrics.png`/`.pdf` are derived from saved records only. Extracted geometry/evaluation reports are explicitly marked DERIVED and retain the source field in a `report` wrapper.
- A missing `resolved-config.json` remains missing. The actual `train-config.json` is retained under its original name. Missing environment, data provenance, stage, and scheduler logs are identified, not fabricated.
- Model weights, optimizer checkpoints, tensor banks (`geometry.pt`, `comparison-features.pt`), and full image datasets are excluded from GitHub. Their absence locally does not establish absence on the cluster. Recorded cluster references are unverified pointers.
- The 100- and 1000-update OT runs use 256-pixel/10-step sampling. The saved SFT score evaluation uses 512-pixel/30-step images and a different preprocessing path. Their effect sizes must not be treated as a controlled method comparison.
- Training curves vary prompt and noise at each update. Scalar loss ratios do not establish parameter-gradient balance. PickScore is an automated score, and validation reuse makes these development results.
- Synthetic results test constructed feature-space examples, not real image quality or a proven cause of a pilot failure. Original analysis scripts remain at the source paths identified in the manifests; they were not relocated with broken relative imports.

## Rebuild and verify

Use `python scripts/package_training_artifacts.py --project-root /path/to/project --output /path/to/NEW_bundle` from this repository. The script needs matplotlib, never downloads data, refuses to overwrite a bundle, and verifies original copy hashes. Missing source directories produce manifests describing the missing evidence.
